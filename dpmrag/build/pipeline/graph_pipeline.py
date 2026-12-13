from utils.json_utils import safe_extract_json
from LLM import LLMOutput
from build.component import Semantic_unit, Entity, Relationship
from config import DPMConfig
from opelog import info_timer
from storage import storage
from typing import Any, Union
from typing import List, Dict
import asyncio
import json
import networkx as nx
import os
import re


def normalize_graph_output(item: Any) -> Union[dict, None]:
    """Normalize one model-produced semantic unit before graph insertion.

    The model sometimes emits variants such as ``Semantic_unit``,
    ``semantic,unit``, or a key with a stray quote/newline prefix.  A few
    repaired objects use ``0``/``None`` as the key.  Recover only unambiguous
    string values and discard units that would otherwise create empty nodes.
    """
    if not isinstance(item, dict):
        return None

    semantic_unit = item.get("semantic_unit")
    if not isinstance(semantic_unit, str) or not semantic_unit.strip():
        semantic_unit = None

        for key, value in item.items():
            normalized_key = re.sub(r"[^a-z]", "", str(key).lower())
            if (
                "semanticunit" in normalized_key
                and isinstance(value, str)
                and value.strip()
            ):
                semantic_unit = value
                break

        if semantic_unit is None and isinstance(item.get("relationships"), list):
            for key in ("0", "None"):
                value = item.get(key)
                if (
                    isinstance(value, str)
                    and value.strip()
                    and value.strip() != "entities"
                ):
                    semantic_unit = value
                    break

    if semantic_unit is None:
        return None

    entities = item.get("entities")
    relationships = item.get("relationships")
    if not isinstance(entities, list):
        entities = []
    if not isinstance(relationships, list):
        relationships = []

    return {
        "semantic_unit": semantic_unit.strip(),
        "entities": [
            value for value in entities if isinstance(value, str) and value.strip()
        ],
        "relationships": [
            value for value in relationships if isinstance(value, str) and value.strip()
        ],
    }


def unwrap_first_dict(value: Any) -> Union[dict, None]:
    """Unwrap nested list responses until a relationship object is found."""
    while isinstance(value, list):
        if not value:
            return None
        value = value[0]
    return value if isinstance(value, dict) else None


def parse_relationship_with_entities(
    relationship: str,
    entities: List[str],
) -> Union[List[str], None]:
    """Parse a relationship without mistaking commas inside entities for separators.

    The requested format is ``source, relation, target``, but dates, locations,
    and person names frequently contain commas.  Prefer exact entity boundaries,
    then use a single exact source or target boundary.  Return ``None`` only when
    the relationship genuinely needs model-assisted reconstruction.
    """
    parts = [part.strip() for part in relationship.split(",")]
    if len(parts) == 3 and all(parts):
        return parts

    entity_values = sorted(
        {
            value.strip()
            for value in entities
            if isinstance(value, str) and value.strip()
        },
        key=len,
        reverse=True,
    )

    candidates = []
    for source in entity_values:
        if not re.match(
            r"^\s*" + re.escape(source) + r"\s*,", relationship, re.IGNORECASE
        ):
            continue
        for target in entity_values:
            match = re.match(
                r"^\s*("
                + re.escape(source)
                + r")\s*,\s*(.*?)\s*,\s*("
                + re.escape(target)
                + r")\s*$",
                relationship,
                re.IGNORECASE,
            )
            if match and match.group(2).strip():
                candidates.append(
                    (len(source) + len(target), source, match.group(2).strip(), target)
                )
    if candidates:
        _, source, relation, target = max(candidates, key=lambda value: value[0])
        return [source, relation, target]

    source_candidates = []
    for source in entity_values:
        match = re.match(
            r"^\s*(" + re.escape(source) + r")\s*,\s*([^,]+?)\s*,\s*(.+?)\s*$",
            relationship,
            re.IGNORECASE,
        )
        if match and all(value.strip() for value in match.groups()):
            source_candidates.append(
                (len(source), source, match.group(2).strip(), match.group(3).strip())
            )
    if source_candidates:
        _, source, relation, target = max(source_candidates, key=lambda value: value[0])
        return [source, relation, target]

    target_candidates = []
    for target in entity_values:
        match = re.match(
            r"^\s*(.+?)\s*,\s*([^,]+?)\s*,\s*(" + re.escape(target) + r")\s*$",
            relationship,
            re.IGNORECASE,
        )
        if match and all(value.strip() for value in match.groups()):
            target_candidates.append(
                (len(target), match.group(1).strip(), match.group(2).strip(), target)
            )
    if target_candidates:
        _, source, relation, target = max(target_candidates, key=lambda value: value[0])
        return [source, relation, target]

    return None


class Graph_pipeline:
    def __init__(self, config: DPMConfig):

        self.config = config
        self.G = self.load_graph()
        self.indices = self.config.indices
        self.data, self.processed_data = self.load_data()
        self.API_request = self.config.API_client
        self.prompt_manager = self.config.prompt_manager
        self.semantic_units = []
        self.entities = []
        self.relationship, self.relationship_lookup = self.load_relationship()
        self.relationship_nodes = []
        self.console = self.config.console

    def check_processed(self, data: Dict) -> bool:
        if data.get("processed"):
            return False
        return True

    def load_graph(self) -> nx.Graph:
        if os.path.exists(self.config.graph_path):
            return storage.load_pickle(self.config.graph_path)
        return nx.Graph()

    def load_data(self) -> List[LLMOutput]:
        data_list = []
        processed_data = []
        with open(self.config.text_decomposition_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                if self.check_processed(data):
                    data_list.append(data)
                else:
                    processed_data.append(data)
        return data_list, processed_data

    def load_relationship(self) -> List[Relationship]:

        if os.path.exists(self.config.relationship_path):
            df = storage.load(self.config.relationship_path)
            relationship = [Relationship.from_df_row(row) for row in df.itertuples()]
            relationship_lookup = {
                relationship.hash_id: relationship for relationship in relationship
            }
            return relationship, relationship_lookup

        return [], {}

    async def build_graph(self):

        self.config.tracker.set(len(self.data), desc="Building graph")
        tasks = []

        for data in self.data:
            tasks.append(self.graph_tasks(data))
        await asyncio.gather(*tasks)
        self.config.tracker.close()

    async def graph_tasks(self, data: Dict):
        text_hash_id = data.get("text_hash_id")
        response = data.get("response")

        new_response = safe_extract_json(response)
        if isinstance(new_response, list):

            Output = new_response

            for output in Output:
                output = normalize_graph_output(output)
                if output is None:
                    continue
                semantic_unit = output.get("semantic_unit")
                entities = output.get("entities")
                relationships = output.get("relationships")

                semantic_unit_hash_id = self.add_semantic_unit(
                    semantic_unit, text_hash_id
                )
                entities_hash_id = self.add_entities(entities, text_hash_id)

                entities_hash_id_re = await self.add_relationships(
                    relationships, text_hash_id, entities
                )
                entities_hash_id.extend(entities_hash_id_re)
                self.add_semantic_belongings(semantic_unit_hash_id, entities_hash_id)
            data["processed"] = True
            self.config.tracker.update()

    def save_data(self):
        with open(self.config.text_decomposition_path, "w", encoding="utf-8") as f:
            self.processed_data.extend(self.data)
            for data in self.processed_data:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")

    def add_semantic_unit(self, semantic_unit: Dict, text_hash_id: str):

        semantic_unit = Semantic_unit(semantic_unit, text_hash_id)
        if self.G.has_node(semantic_unit.hash_id):
            self.G.nodes[semantic_unit.hash_id]["weight"] += 1

            current_text_hash_ids = self.G.nodes[semantic_unit.hash_id]["text_hash_id"]
            if text_hash_id not in current_text_hash_ids:
                current_text_hash_ids.append(text_hash_id)
        else:
            self.G.add_node(
                semantic_unit.hash_id,
                text_hash_id=semantic_unit.text_hash_id,
                context=semantic_unit.raw_context,
                type="semantic_unit",
                weight=1,
            )
            self.semantic_units.append(semantic_unit)
        return semantic_unit.hash_id

    def add_entities(self, entities, text_hash_id):

        entities_hash_id = []

        for entity in entities:
            entity_obj = Entity(entity, text_hash_id)
            entities_hash_id.append(entity_obj.hash_id)

            if self.G.has_node(entity_obj.hash_id):
                self.G.nodes[entity_obj.hash_id]["weight"] += 1

                current_text_hash_ids = self.G.nodes[entity_obj.hash_id]["text_hash_id"]
                if text_hash_id not in current_text_hash_ids:
                    current_text_hash_ids.append(text_hash_id)

            else:
                self.G.add_node(
                    entity_obj.hash_id,
                    text_hash_id=entity_obj.text_hash_id,
                    context=entity_obj.raw_context,
                    type="entity",
                    weight=1,
                )
                self.entities.append(entity_obj)

        return entities_hash_id

    def add_semantic_belongings(self, semantic_unit_hash_id: str, hash_id: List[str]):
        for entity_hash_id in hash_id:

            if self.G.has_edge(semantic_unit_hash_id, entity_hash_id):
                self.G[semantic_unit_hash_id][entity_hash_id]["weight"] += 1
            else:
                self.G.add_edge(semantic_unit_hash_id, entity_hash_id, weight=1)

    async def add_relationships(
        self,
        relationships: List[str],
        text_hash_id: str,
        entities: List[str],
    ):
        entities_hash_id = []
        for relationship_text in relationships:

            relationship = parse_relationship_with_entities(relationship_text, entities)
            if relationship is None:
                fragments = [part.strip() for part in relationship_text.split(",")]
                relationship = await self.reconstruct_relationship(fragments)

            if (
                not isinstance(relationship, list)
                or len(relationship) != 3
                or not all(
                    isinstance(value, str) and value.strip() for value in relationship
                )
            ):
                continue
            relationship = [value.strip() for value in relationship]

            relationship = Relationship(relationship, text_hash_id)
            hash_id = relationship.hash_id
            if hash_id in self.relationship_lookup:
                Re = self.relationship_lookup[hash_id]
                Re.add(relationship.raw_context)

                if text_hash_id not in Re.text_hash_id:
                    Re.text_hash_id.append(text_hash_id)
                continue

            self.relationship.append(relationship)
            self.relationship_lookup[hash_id] = relationship

            for node in [relationship.source, relationship.target, relationship]:
                if not self.G.has_node(node.hash_id):
                    self.G.add_node(
                        node.hash_id,
                        text_hash_id=node.text_hash_id,
                        context=node.raw_context,
                        type="entity"
                        if node in [relationship.source, relationship.target]
                        else "relationship",
                        weight=1,
                    )
                    if node in [relationship.source, relationship.target]:
                        self.relationship_nodes.append(node)
                        entities_hash_id.append(node.hash_id)

                else:

                    current_text_hash_ids = self.G.nodes[node.hash_id]["text_hash_id"]
                    if text_hash_id not in current_text_hash_ids:
                        current_text_hash_ids.append(text_hash_id)

            for edge in [
                (relationship.source.hash_id, relationship.hash_id),
                (relationship.hash_id, relationship.target.hash_id),
            ]:
                if not self.G.has_edge(*edge):
                    self.G.add_edge(*edge, weight=1)
                else:
                    self.G[edge[0]][edge[1]]["weight"] += 1
        return entities_hash_id

    async def reconstruct_relationship(self, relationship: List[str]) -> List[str]:

        query = self.prompt_manager.relationship_reconstraction.format(
            relationship=relationship
        )
        json_format = self.prompt_manager.relationship_reconstraction_json
        input_data = {"query": query, "response_format": json_format}
        response = await self.API_request(input_data)
        new_response = safe_extract_json(response)
        if isinstance(new_response, list) and new_response:
            opt = unwrap_first_dict(new_response)
        elif isinstance(new_response, dict):
            opt = new_response
        else:
            opt = None
        if not opt:
            return ["", "", ""]
        else:
            return [
                opt.get("source", ""),
                opt.get("relation") or opt.get("relationship", ""),
                opt.get("target", ""),
            ]

    def save_semantic_units(self):
        semantic_units = []
        for semantic_unit in self.semantic_units:
            semantic_units.append(
                {
                    "hash_id": semantic_unit.hash_id,
                    "human_readable_id": semantic_unit.human_readable_id,
                    "type": "semantic_unit",
                    "context": semantic_unit.raw_context,
                    "text_hash_id": self.G.nodes[semantic_unit.hash_id]["text_hash_id"],
                    "weight": self.G.nodes[semantic_unit.hash_id]["weight"],
                    "embedding": None,
                    "insert": None,
                }
            )
        G_semantic_units = [
            node
            for node in self.G.nodes
            if self.G.nodes[node]["type"] == "semantic_unit"
        ]
        assert len(semantic_units) == len(
            G_semantic_units
        ), f"The number of semantic units is not equal to the number of nodes in the graph. {len(semantic_units)} != {len(G_semantic_units)}"
        return semantic_units

    def save_entities(self):
        entities = []

        for entity in self.entities:
            entities.append(
                {
                    "hash_id": entity.hash_id,
                    "human_readable_id": entity.human_readable_id,
                    "type": "entity",
                    "context": entity.raw_context,
                    "text_hash_id": self.G.nodes[entity.hash_id]["text_hash_id"],
                    "weight": self.G.nodes[entity.hash_id]["weight"],
                    "embedding": None,
                    "insert": None,
                }
            )

        for node in self.relationship_nodes:
            entities.append(
                {
                    "hash_id": node.hash_id,
                    "human_readable_id": node.human_readable_id,
                    "type": "entity",
                    "context": node.raw_context,
                    "text_hash_id": self.G.nodes[node.hash_id]["text_hash_id"],
                    "weight": self.G.nodes[node.hash_id]["weight"],
                    "embedding": None,
                    "insert": None,
                }
            )
        G_entities = [
            node for node in self.G.nodes if self.G.nodes[node]["type"] == "entity"
        ]
        assert len(entities) == len(
            G_entities
        ), f"The number of entities is not equal to the number of nodes in the graph. {len(entities)} != {len(G_entities)}"
        return entities

    def save_relationships(self):
        relationships = []
        for relationship in self.relationship:
            relationships.append(
                {
                    "hash_id": relationship.hash_id,
                    "human_readable_id": relationship.human_readable_id,
                    "type": "relationship",
                    "unique_relationship": list(relationship.unique_relationship),
                    "context": relationship.raw_context,
                    "text_hash_id": self.G.nodes[relationship.hash_id]["text_hash_id"],
                    "weight": self.G.nodes[relationship.hash_id]["weight"],
                    "embedding": None,
                    "insert": None,
                }
            )
        relation_nodes = [
            node
            for node in self.G.nodes
            if self.G.nodes[node]["type"] == "relationship"
        ]
        assert len(relationships) == len(
            relation_nodes
        ), f"The number of relationships is not equal to the number of edges in the graph. {len(relationships)} != {len(relation_nodes)}"
        return relationships

    def save(self):
        semantic_units = self.save_semantic_units()
        entities = self.save_entities()
        relationships = self.save_relationships()
        storage(semantic_units).save_parquet(
            self.config.semantic_units_path,
            append=os.path.exists(self.config.semantic_units_path),
        )
        storage(entities).save_parquet(
            self.config.entities_path, append=os.path.exists(self.config.entities_path)
        )
        storage(relationships).save_parquet(
            self.config.relationship_path,
            append=os.path.exists(self.config.relationship_path),
        )
        self.console.print(
            "[green]Semantic units, entities and relationships stored[/green]"
        )

    def save_graph(self):
        if self.data == []:
            return None
        storage(self.G).save_pickle(self.config.graph_path)
        self.console.print("[green]Graph stored[/green]")

    @info_timer(message="Graph Pipeline")
    async def main(self):
        await self.build_graph()
        self.save()
        self.save_graph()
        self.indices.store_all_indices(self.config.indices_path)
        self.save_data()
