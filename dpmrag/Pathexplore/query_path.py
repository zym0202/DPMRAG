from utils.json_utils import safe_extract_json
from .path_explore_nwx import (
    get_paths_text_only,
    path_explore_multi,
    path_explore_single,
    scene_path_explore_opt,
)
from config import DPMConfig
from sklearn.metrics.pairwise import cosine_similarity
from storage import Mapper
from storage import storage
import json
import numpy as np
import os
import re
import torch


class PathAnalysis:
    def __init__(self, config: DPMConfig, mapper=None, graph=None):

        self.config = config
        self.mapper = mapper if mapper is not None else self.load_mapper()
        self.G = graph if graph is not None else self.load_graph()
        self.update_graph()
        if mapper is None:
            self.mapper.add_embedding(self.config.embedding)
        self.id_to_type = {id: self.G.nodes[id].get("type") for id in self.G.nodes}
        if mapper is not None and hasattr(self.mapper, "id_to_text"):
            self.id_to_text = self.mapper.id_to_text
            self.accurate_id_to_text = self.mapper.accurate_id_to_text
        else:
            self.id_to_text, self.accurate_id_to_text = self.mapper.generate_id_to_text(
                ["entity"]
            )
        self.topk = self.config.exploration.topk
        self.top_k = self.config.exploration.entity_match_topk
        semantic_unit_ids = self.get_semantic_unit_ids()
        self.sem_feature_matrix(semantic_unit_ids)
        self.build_feature_matrix(self.g_data)

    def load_mapper(self) -> Mapper:

        mapping_list = [
            self.config.semantic_units_path,
            self.config.entities_path,
            self.config.relationship_path,
            self.config.text_path,
        ]

        for path in mapping_list:
            if not os.path.exists(path):
                raise Exception(
                    f"{path} not found, Please check cache integrity. You may need to rebuild the database due to the loss of cache files."
                )

        mapper = Mapper(mapping_list)

        return mapper

    def load_graph(self):

        if os.path.exists(self.config.graph_path):
            G = storage.load(self.config.graph_path)

        return G

    def update_graph(self):

        update_G = self.G.copy()

        nodes_to_remove = [
            node
            for node, attr in update_G.nodes(data=True)
            if attr.get("type") == "semantic_unit"
        ]
        update_G.remove_nodes_from(nodes_to_remove)

        graph_data = {
            "entities": [
                {"entity_name": node, "entity_id": idx, **update_G.nodes[node]}
                for idx, node in enumerate(update_G.nodes())
            ]
        }
        self.up_G = update_G
        self.g_data = graph_data

    def core_entity(self, query, text_chunk):

        query_reqs = self.config.prompt_manager.sence_explore.format(
            question=query, text=text_chunk
        )
        query_response = self.config.API_client.request(
            {
                "query": query_reqs,
                "response_format": self.config.prompt_manager.sence_reexplore_json,
            }
        )

        optimize_response = safe_extract_json(query_response)

        if isinstance(optimize_response, list):
            return optimize_response[0]
        else:
            return optimize_response

    def process_query(self, query):

        query_reqs = self.config.prompt_manager.query_analysis.format(question=query)
        query_response = self.config.API_client.request(
            {
                "query": query_reqs,
                "response_format": self.config.prompt_manager.query_pro_json,
            }
        )

        optimize_response = safe_extract_json(query_response)

        if isinstance(optimize_response, list):
            return optimize_response[0]
        else:
            return optimize_response

    def exp_paths(self, origin_query, query_result):

        query_mapping_dict = self.get_indicator_id(query_result)
        query_entity_list = query_mapping_dict["entities"]
        query_prepath_list = query_mapping_dict["paths"]
        accurate_results = self.accurate_search(query_mapping_dict)

        emb_search = self.feature_search(query_mapping_dict, self.g_data)

        topk_entity = self.union_and_weight_results(
            query_mapping_dict["id_mapping"],
            accurate_results,
            emb_search,
            top_k=self.top_k,
        )

        if len(query_entity_list) <= 1:
            paths_get_id, paths_get = path_explore_single(
                self.config,
                self.up_G,
                origin_query,
                topk_entity,
                top_k=2 * self.topk,
                hop=self.config.exploration.hop,
            )

        else:
            paths_get_id, paths_get = path_explore_multi(
                self.config,
                self.up_G,
                origin_query,
                query_mapping_dict,
                topk_entity,
                top_k=self.topk,
                hop=self.config.exploration.hop,
            )

        paths_get_ids = []

        if isinstance(paths_get_id, dict):
            for path_list in paths_get_id.values():
                paths_get_ids.extend(path_list)
        elif isinstance(paths_get_id, list):

            paths_get_ids = paths_get_id

        try:

            llm_paths = query_prepath_list[-1]
        except (IndexError, KeyError):
            llm_paths = []
        return paths_get_ids, paths_get, llm_paths

    def complete_path_explore(self, query):
        get_query = self.process_query(query)
        get_paths_id, get_paths, llm_path = self.exp_paths(query, get_query)

        return get_paths_id, get_paths, llm_path

    def cosine_similarity(self, vec1, vec2):
        vec1_normalized = vec1 / np.linalg.norm(vec1, axis=1, keepdims=True)
        vec2_normalized = vec2 / np.linalg.norm(vec2, axis=1, keepdims=True)
        return cosine_similarity(vec1_normalized, vec2_normalized)

    def decompose_query(self, query: str):

        query = self.config.prompt_manager.decompose_query.format(query=query)
        response = self.config.API_client.request(
            {
                "query": query,
                "response_format": self.config.prompt_manager.decomposed_text_json,
            }
        )

        if isinstance(response, str):

            if response.startswith("[") and response.endswith("]"):
                try:
                    content = json.loads(response)
                    return content
                except json.JSONDecodeError:

                    if response.startswith("[") and response.endswith("]"):
                        content = response[1:-1].strip()
                        items = [
                            item.strip().strip("\"'").strip()
                            for item in content.split(",")
                        ]
                        return items
            else:

                elements = []
                for line in response.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("-"):
                        line = line[1:].strip()
                    elements.append(line)
                return elements

        if isinstance(response, dict) and "elements" in response:
            return response["elements"]

        return []

    def accurate_search(self, entity_mapping_dict):
        query_entity_list = entity_mapping_dict["entities"]
        accurate_results = {}
        q_entity_to_id = entity_mapping_dict.get("entity_mapping", {})

        for entity in query_entity_list:
            q_entity_id = q_entity_to_id[entity]

            pattern = re.compile(
                r"^" + r"\s+".join(map(re.escape, entity.lower().split())) + r"$"
            )

            result = [
                id
                for id, text in self.accurate_id_to_text.items()
                if pattern.search(text.lower())
            ]
            if result:
                accurate_results[q_entity_id] = result
        return accurate_results

    def feature_search(self, entity_mapping_dict, graph_data):
        """Search node features and include nodes from the corresponding clusters."""
        query_entity_list = entity_mapping_dict["entities"]
        q_entity_to_id = entity_mapping_dict.get("entity_mapping", {})

        results = []
        for entity in query_entity_list:
            q_entity_id = q_entity_to_id[entity]
            embedding_array = np.array(
                self.config.embedding_client.request(entity), dtype=np.float32
            )

            if embedding_array is None:
                continue

            similarities = self.cosine_similarity(
                embedding_array.reshape(1, -1), self.feature_matrix
            )[0]

            top_k = min(self.top_k, len(similarities))
            top_indices = np.argsort(similarities)[-top_k:][::-1]

            entity_results = []
            for idx in top_indices:
                graph_entity = graph_data["entities"][idx]

                entity_results.append(
                    {
                        "entity_name": graph_entity["entity_name"],
                        "similarity": float(similarities[idx]),
                        "context": graph_entity["context"],
                        "entity_id": idx,
                    }
                )

            results.append(
                {
                    "query_entity": entity,
                    "q_entity_id": q_entity_id,
                    "matches": entity_results,
                }
            )

        return results

    def union_and_weight_results(
        self,
        qe_map_list,
        accurate_results,
        weighted_results,
        top_k=10,
        accurate_weight=1,
        weight_strategy="sum",
    ):

        entity_weights = {}

        for entity_id in qe_map_list.keys():
            entity_weights[entity_id] = {}

        if accurate_results:
            for entity_id, node_list in accurate_results.items():

                if node_list:
                    for node_id in node_list:
                        entity_weights[entity_id][node_id] = accurate_weight

        for weighted_result in weighted_results:
            entity_id = weighted_result.get("q_entity_id")
            if entity_id not in entity_weights:
                continue

            for match in weighted_result.get("matches", []):

                if isinstance(match, dict):
                    node_id = match.get("entity_name")
                    weight = match.get("similarity", 1.0)
                else:
                    continue

                if node_id is not None:

                    if node_id in entity_weights[entity_id]:
                        if weight_strategy == "sum":
                            entity_weights[entity_id][node_id] += weight
                        elif weight_strategy == "max":
                            entity_weights[entity_id][node_id] = max(
                                entity_weights[entity_id][node_id], weight
                            )
                    else:
                        entity_weights[entity_id][node_id] = weight

        final_results = {}
        for entity_id, weights_dict in entity_weights.items():

            entity_results = []
            for node_id, weight in weights_dict.items():
                result_item = {"entity_name": node_id, "weight": weight}
                entity_results.append(result_item)

            entity_results.sort(key=lambda x: x["weight"], reverse=True)
            topk_results = entity_results[:top_k]

            final_results[entity_id] = [item["entity_name"] for item in topk_results]

        return final_results

    def query_reexplore(self, question, scene_text, retry_num, max_explore_depth=None):

        max_explore_depth = max_explore_depth or self.config.exploration.memory_depth
        base_depth = min(retry_num + 1, max_explore_depth)
        original_question, original_scene_text = question, scene_text

        accumulated_paths = []
        accumulated_su_ids = []
        current_question, current_scene_text = question, scene_text

        depth_compensation = 0
        compensated = False
        depth = 0

        while (
            depth < (base_depth + depth_compensation)
            and (base_depth + depth_compensation) <= max_explore_depth
        ):

            if accumulated_su_ids:
                latest_su_ids = accumulated_su_ids[-1]
                su_texts = []
                for su in latest_su_ids:
                    su_texts.extend(
                        text.strip()
                        for text in get_paths_text_only([[su]], self.G)
                        if text.strip()
                    )
                base_text = "\n".join(su_texts) if su_texts else original_scene_text
            else:
                base_text = current_scene_text

            key_dit = self.core_entity(current_question, base_text)
            initial_entities = [
                str(ent).strip()
                for ent in key_dit.get("key", [])
                if ent and str(ent).strip()
            ]
            if len(initial_entities) < 2:
                key_dit = self.core_entity(original_question, original_scene_text)
                initial_entities = [
                    str(ent).strip()
                    for ent in key_dit.get("key", [])
                    if ent and str(ent).strip()
                ]
                if len(initial_entities) < 2:
                    depth += 1
                    continue

            next_text = base_text
            for ent in sorted(initial_entities, key=len, reverse=True):
                if re.search(rf"\b{re.escape(ent)}\b", next_text):
                    next_text = re.sub(rf"\b{re.escape(ent)}\b", "[MASK]", next_text)

            query_data = {
                "entities": initial_entities,
                "key": initial_entities,
                "paths": [p for sublist in accumulated_paths for p in sublist]
                if accumulated_paths
                else [],
            }
            key_dict = self.get_indicator_id(query_data)
            accurate_results = self.accurate_search(key_dict)
            emb_search = self.feature_search(key_dict, self.g_data)
            topk_entity = self.union_and_weight_results(
                key_dict["id_mapping"], accurate_results, emb_search, top_k=self.top_k
            )

            new_paths, new_su = scene_path_explore_opt(
                self.config,
                self.G,
                base_text,
                topk_entity,
                self.su_feature_matrix,
                self.semantic_node_indices,
            )

            if new_paths and new_su:
                current_question = initial_entities[1]
                current_scene_text = next_text
                accumulated_paths.append(new_paths)
                accumulated_su_ids.append(new_su)
                compensated = False
            else:

                current_question, current_scene_text = (
                    original_question,
                    original_scene_text,
                )
                target_ent = initial_entities[1].strip()
                if target_ent and re.search(
                    rf"\b{re.escape(target_ent)}\b", current_scene_text
                ):
                    current_scene_text = re.sub(
                        rf"\b{re.escape(target_ent)}\b", "[MASK]", current_scene_text
                    )

                if (
                    not compensated
                    and (base_depth + depth_compensation + 1) <= max_explore_depth
                ):
                    depth_compensation += 1
                    compensated = True

            depth += 1

        final_paths = (
            [p for sublist in accumulated_paths for p in sublist]
            if accumulated_paths
            else []
        )
        final_su_flat = (
            [su for sublist in accumulated_su_ids for su in sublist]
            if accumulated_su_ids
            else []
        )
        final_su = self.get_semantic_text(final_su_flat) if final_su_flat else []
        final_paths_text = (
            get_paths_text_only(final_paths, self.G) if final_paths else ""
        )

        return final_paths, final_paths_text, final_su

    def get_semantic_text(self, su_id_list):
        """Retrieve semantic text using the simplified lookup procedure."""
        if not su_id_list or not isinstance(su_id_list, list):
            return []

        su_results = []

        for idx in su_id_list:
            if idx is None:
                continue

            text_id = self.G.nodes[idx]["text_hash_id"]

            su_results.append(
                {
                    "entity_id": idx,
                    "content": self.G.nodes[idx]["context"],
                    "text_hash_id": text_id,
                }
            )

        return su_results

    def build_feature_matrix(self, graph_data):
        """Build a feature matrix from graph_data."""
        all_embeddings = []
        node_indices = []

        for entity_data in graph_data["entities"]:
            entity_name = entity_data["entity_name"]

            if entity_name not in self.mapper.embeddings:
                print(f"Warning: Entity '{entity_name}' not found in embeddings")
                continue

            emb = self.mapper.embeddings[entity_name]

            if isinstance(emb, torch.Tensor):
                emb = emb.detach().numpy()
            elif not isinstance(emb, np.ndarray):
                emb = np.array(emb, dtype=np.float32)

            all_embeddings.append(emb)
            node_indices.append(entity_data["entity_id"])

        if all_embeddings:
            self.feature_matrix = np.vstack(all_embeddings)
            self.node_indices = node_indices
        else:
            self.feature_matrix = np.array([])
            self.node_indices = []

    def deduplicate(self, lst):
        seen = []
        for item in lst:
            if item not in seen:
                seen.append(item)
        return seen

    def get_indicator_id(self, query_list):
        query_entity_list = query_list["entities"]

        query_key_list = query_list.get("key", [])
        query_prepath_list = query_list["paths"]

        entity_to_id = {}
        id_to_entity = {}
        entity_counter = 1

        for entity in query_entity_list:
            entity_id = "02d"
            entity_to_id[entity] = entity_id
            id_to_entity[entity_id] = entity
            entity_counter += 1

        replaced_paths = []
        valid_paths = []

        for path in query_prepath_list:
            replaced_path = []
            for item in path:
                if item in entity_to_id:
                    replaced_path.append(entity_to_id[item])
                else:
                    replaced_path.append(item)

            path_str = " ".join(str(item) for item in replaced_path)
            e_count = path_str.count("e")

            if e_count >= 2:
                replaced_paths.append(replaced_path)
                valid_paths.append(path)

        replaced_keys = []
        for key_entity in query_key_list:
            if key_entity in entity_to_id:
                replaced_keys.append(entity_to_id[key_entity])

        result = {
            "entities": query_entity_list,
            "key": query_key_list,
            "paths": valid_paths,
            "replaced_paths": replaced_paths,
            "replaced_keys": replaced_keys,
            "entity_mapping": entity_to_id,
            "id_mapping": id_to_entity,
        }

        return result

    def sem_feature_matrix(self, relate_data):
        """Build a feature matrix from a list of node identifiers."""
        all_embeddings = []
        self.semantic_node_indices = []

        for entity_id in relate_data:
            if entity_id in self.mapper.embeddings:
                emb = self.mapper.embeddings[entity_id]

                if isinstance(emb, torch.Tensor):
                    emb = emb.detach().numpy()
                elif not isinstance(emb, np.ndarray):
                    emb = np.array(emb, dtype=np.float32)

                all_embeddings.append(emb)
                self.semantic_node_indices.append(entity_id)
            else:
                print(f"Warning: Entity '{entity_id}' not found in embeddings")

        if all_embeddings:
            self.su_feature_matrix = np.vstack(all_embeddings)
        else:
            self.su_feature_matrix = np.array([])

    def get_semantic_unit_ids(self):
        """Retrieve all semantic_unit node identifiers directly from graph G."""
        valid_semantic_ids = []
        for node_id in self.G.nodes():
            node_type = self.G.nodes[node_id].get("type", "")
            if node_type == "semantic_unit":
                valid_semantic_ids.append(node_id)
        return valid_semantic_ids
