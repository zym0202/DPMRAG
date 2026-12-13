from utils.json_utils import safe_extract_json
from LLM.local_embedding import get_embedding_model
from Pathexplore.query_path import PathAnalysis
from config import DPMConfig
from search.Answer_base import Answer
from sklearn.metrics.pairwise import cosine_similarity
from storage import Mapper
from storage import storage
import ast
import numpy as np
import os
import re
import torch


class SelfReflection:
    def __init__(self, config: DPMConfig):

        self.config = config
        self.mapper = self.load_mapper()
        self.G = self.load_graph()
        self.mapper.add_embedding(self.config.embedding)
        self.text_mapper = self.load_text_mapper()

        self.id_to_text, self.accurate_id_to_text = self.mapper.generate_id_to_text(
            ["entity"]
        )
        self.get_text = self.mapper.get_textchunk
        self.get_text_title = self.mapper.get_textchunk_title
        self._semantic_units = None
        self.top_k = self.config.exploration.topk
        self.path_explorer = PathAnalysis(self.config, mapper=self.mapper, graph=self.G)
        self.re_valid = True
        semantic_unit_ids = self.get_semantic_unit_ids()
        self.sem_feature_matrix(semantic_unit_ids)

        self.generate_all_text_embeddings()

    def load_text_mapper(self):

        mapping_list = [self.config.text_path]

        for path in mapping_list:
            if not os.path.exists(path):
                raise Exception(
                    f"{path} not found, Please check cache integrity. You may need to rebuild the database due to the loss of cache files."
                )

        mapper = Mapper(mapping_list)

        return mapper

    def load_mapper(self):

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

    def answer_judge(self, query, llm_path, search_info, llm_answer):

        query_reqs = self.config.prompt_manager.question_score.format(
            question=query, path=llm_path, info=search_info, answer=llm_answer
        )
        query_response = self.config.API_client.request(
            {
                "query": query_reqs,
                "response_format": self.config.prompt_manager.question_rescore_json,
            }
        )

        optimize_response = safe_extract_json(query_response)

        if isinstance(optimize_response, dict):
            decisions = optimize_response.get("questions", [])
            return "YES" if decisions == ["YES"] else "NO"
        return "YES" if optimize_response == "YES" else "NO"

    def reflect_valid(self, query, pre_length=2):

        query_scene_text = self.semantic_feature_search(query)

        path_id_list, path_list, llm_path = self.path_explorer.complete_path_explore(
            query
        )

        if self.re_valid == True:

            (
                sup_path_id,
                sup_path_list,
                new_clean_ans,
                sup_text_chunk,
            ) = self.query_rebuild(
                query, path_id_list, path_list, llm_path, query_scene_text
            )

            return new_clean_ans, sup_text_chunk

        else:

            sup_context = self.get_formatted_context(path_id_list)
            cdd_path_chunk = (
                self.pro_top_text_block(path_id_list, self.top_k, query) or []
            )
            cdd_scene_chunk = self.text_weight_combine([], query_scene_text, []) or []

            cdd_all_chunk = cdd_scene_chunk + cdd_path_chunk
            cdd_all_text = self.get_context(sup_context, cdd_all_chunk)
            llm_answer = self.answer(query, cdd_all_text, llm_path)
            llm_out = llm_answer.response
            clean_ans = self.clean_answer(llm_out)

            return clean_ans, cdd_all_chunk

    def query_rebuild(
        self,
        question,
        candidate_paths_id,
        candidate_paths,
        llm_path,
        sim_scene_text,
        retry_count=0,
    ):

        cdd_path_chunk = (
            self.pro_top_text_block(candidate_paths_id, self.top_k, question) or []
        )
        cdd_scene_chunk = self.text_weight_combine([], sim_scene_text, []) or []

        cdd_scene_text = self.get_context([], cdd_scene_chunk)
        cdd_all_chunk = cdd_scene_chunk + cdd_path_chunk
        cdd_all_text = self.get_context([], cdd_all_chunk)
        cdd_path_text = self.get_context([], cdd_path_chunk)

        answer_consistency, cdd_ans, scene_ans = self.consistency_evaluation(
            question, cdd_path_text, cdd_all_text, llm_path
        )
        answer_judge_res = self.answer_judge(question, llm_path, cdd_path_text, cdd_ans)

        if answer_judge_res == "YES" and answer_consistency == True:
            return candidate_paths_id, candidate_paths, cdd_ans, cdd_path_chunk

        if answer_consistency == True:
            answer_judge_all = self.answer_judge(
                question, llm_path, cdd_all_text, scene_ans
            )
            if answer_judge_all == "YES":
                return candidate_paths_id, candidate_paths, scene_ans, cdd_all_chunk

        if retry_count < self.config.exploration.reflection_retries:
            new_paths_id, new_paths, new_su_id = self.path_explorer.query_reexplore(
                question, cdd_scene_text, retry_count
            )
            if new_paths_id:
                if answer_consistency == True:
                    filter_cand_paths_id = candidate_paths_id[
                        : self.config.exploration.topk
                    ]
                    filter_cand_paths = candidate_paths[: self.config.exploration.topk]
                    extended_paths_id = filter_cand_paths_id + new_paths_id
                    extended_paths = filter_cand_paths + new_paths
                    extended_su = new_su_id
                else:
                    filter_cand_paths_id = candidate_paths_id[
                        : self.config.exploration.branch_topk
                    ]
                    filter_cand_paths = candidate_paths[
                        : self.config.exploration.branch_topk
                    ]
                    extended_paths_id = new_paths_id + filter_cand_paths_id
                    extended_paths = new_paths + filter_cand_paths
                    extended_su = new_su_id
            else:
                extended_paths_id = candidate_paths_id
                extended_paths = candidate_paths
                extended_su = cdd_scene_chunk

            return self.query_rebuild(
                question,
                extended_paths_id,
                extended_paths,
                llm_path,
                extended_su,
                retry_count + 1,
            )

        return candidate_paths_id, candidate_paths, scene_ans, cdd_scene_chunk

    def clean_answer(self, text):

        cleaned = re.sub(r"<think>|</think>|\n", "", text)

        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        cleaned = re.sub(r'^[\'",]+|[\'",]+$', "", cleaned)
        return cleaned

    def get_context(self, related_path, related_text):
        select_texts = []

        if related_path:
            select_texts.append(f"{related_path}\n")

        for chunk in related_text or []:
            if "text_content" in chunk:
                select_texts.append(chunk["text_content"] + "\n")
            else:
                select_texts.append("\n")
        combined_text = "".join(select_texts)

        return combined_text

    def deduplicate(self, lst):
        seen = []
        for item in lst:
            if item not in seen:
                seen.append(item)
        return seen

    def pro_top_text_block(
        self, path_results, topk, query=None, node_topk=None, first_node_weight=None
    ):
        """Retrieve the most similar text chunks for path nodes. Apply first_node_weight only when a node first appears as the head of a path."""
        node_topk = node_topk or self.config.exploration.node_text_topk
        first_node_weight = (
            self.config.exploration.first_node_weight
            if first_node_weight is None
            else first_node_weight
        )
        if path_results and not isinstance(path_results[0], (list, tuple)):
            path_results = [[item] for item in path_results]

        node_to_texts = {}
        all_texts_set = set()

        for path in path_results:
            for node_id in path:
                if node_id in self.G.nodes:
                    node_data = self.G.nodes[node_id]
                    if "text_hash_id" in node_data:
                        raw_text_hash_id = node_data["text_hash_id"]
                        processed_ids = self.process_text_hash_ids(raw_text_hash_id)
                        node_to_texts[node_id] = processed_ids
                        all_texts_set.update(processed_ids)

        node_top_texts = {}
        if query and all_texts_set:

            all_similar_texts = self.find_similar_texts(
                query,
                top_k=len(all_texts_set),
                text_ids=all_texts_set,
            )
            text_similarity_map = {
                item["text_hash_id"]: item["similarity"] for item in all_similar_texts
            }

            for node_id, text_ids in node_to_texts.items():
                node_texts_with_sim = [
                    (tid, text_similarity_map.get(tid, 0)) for tid in text_ids
                ]

                node_texts_with_sim.sort(key=lambda x: x[1], reverse=True)
                top_texts = [tid for tid, _ in node_texts_with_sim[:node_topk]]
                node_top_texts[node_id] = set(top_texts)
        else:

            for node_id, text_ids in node_to_texts.items():
                node_top_texts[node_id] = set(text_ids[:node_topk])

        text_chunk_ids = {}
        text_occurrence_count = {}
        first_node_seen = set()

        for path in path_results:
            path_weight = 1.0
            path_texts = set()
            path_nodes = list(path)

            for j, node_id in enumerate(path_nodes):
                weight = path_weight

                if j == 0:
                    if node_id not in first_node_seen:
                        weight += first_node_weight
                        first_node_seen.add(node_id)

                if node_id in node_top_texts:
                    for text_hash_id in node_top_texts[node_id]:
                        text_hash_id = (
                            str(text_hash_id)
                            if not isinstance(text_hash_id, (str, int))
                            else text_hash_id
                        )

                        text_chunk_ids[text_hash_id] = (
                            text_chunk_ids.get(text_hash_id, 0.0) + weight
                        )
                        path_texts.add(text_hash_id)

            for text_hash_id in path_texts:
                text_occurrence_count[text_hash_id] = (
                    text_occurrence_count.get(text_hash_id, 0) + 1
                )

        merged_results = []
        total_paths = len(path_results)
        for text_hash_id, weight in text_chunk_ids.items():
            text_content = self.get_text(text_hash_id)
            text_title = self.get_text_title(text_hash_id)
            occurrence_count = text_occurrence_count.get(text_hash_id, 0)

            intersection_strength = (
                occurrence_count / total_paths if total_paths > 0 else 0.0
            )

            final_weight = weight * (1.0 + intersection_strength)

            merged_results.append(
                {
                    "text_hash_id": text_hash_id,
                    "title": text_title,
                    "weight": final_weight,
                    "text_content": text_content,
                    "intersection_strength": intersection_strength,
                    "occurrence_count": occurrence_count,
                    "is_semantic_filtered": bool(query),
                }
            )

        merged_results.sort(key=lambda x: x["weight"], reverse=True)
        topk_results = merged_results[: min(topk, len(merged_results))]
        return topk_results if topk_results else None

    def get_all_text_ids_and_contents(self):
        """Retrieve all text identifiers and contents from the mapper data sources."""
        all_text_data = []

        for datasource in self.text_mapper.datasources:
            if hasattr(datasource, "iterrows"):
                for idx, row in datasource.iterrows():

                    text_id = row.get("hash_id")
                    text_content = row.get("context", "")
                    text_title = row.get("title", "")

                    all_text_data.append(
                        {
                            "text_id": text_id,
                            "content": text_content,
                            "title": text_title,
                        }
                    )

        return all_text_data

    def generate_all_text_embeddings(self):
        """Generate embedding vectors for all text chunks."""

        model_path = self.config.embedding_config["embedding_model_name"]
        model = get_embedding_model(model_path)
        self.model = model

        all_text_data = self.get_all_text_ids_and_contents()

        all_texts = []
        text_info = []

        for text_item in all_text_data:
            text_id = text_item["text_id"]
            text_content = text_item["content"]
            text_title = text_item["title"]

            all_texts.append(text_content)
            text_info.append(
                {"text_id": text_id, "title": text_title, "content": text_content}
            )

        cache_path = os.path.join(
            self.config.cache, "runtime_text_embeddings_minilm.npz"
        )
        source_stat = os.stat(self.config.text_path)
        text_ids = np.asarray([item["text_id"] for item in text_info], dtype=str)
        all_embeddings = None

        if os.path.exists(cache_path):
            try:
                with np.load(cache_path, allow_pickle=False) as cache:
                    cache_ids = cache["text_ids"]
                    cache_embeddings = cache["embeddings"]
                    cache_size = int(cache["source_size"][0])
                    cache_mtime = int(cache["source_mtime_ns"][0])
                    cache_model = str(cache["model_path"][0])
                if (
                    cache_size == source_stat.st_size
                    and cache_mtime == source_stat.st_mtime_ns
                    and cache_model == model_path
                    and np.array_equal(cache_ids, text_ids)
                    and len(cache_embeddings) == len(text_info)
                ):
                    all_embeddings = cache_embeddings
            except (OSError, KeyError, ValueError):
                all_embeddings = None

        if all_embeddings is None:
            print(f"Generating embeddings for {len(all_texts)} text chunks...")
            all_embeddings = model.encode(all_texts)
            temp_cache_path = cache_path + ".tmp.npz"
            np.savez(
                temp_cache_path,
                text_ids=text_ids,
                embeddings=all_embeddings,
                source_size=np.asarray([source_stat.st_size], dtype=np.int64),
                source_mtime_ns=np.asarray([source_stat.st_mtime_ns], dtype=np.int64),
                model_path=np.asarray([model_path]),
            )
            os.replace(temp_cache_path, cache_path)

        self.text_embeddings = {}
        for i, embedding in enumerate(all_embeddings):
            text_id = text_info[i]["text_id"]
            self.text_embeddings[text_id] = {
                "embedding": embedding,
                "title": text_info[i]["title"],
                "content": text_info[i]["content"],
            }

        return all_embeddings

    def find_similar_texts(self, query_text, top_k=5, text_ids=None):
        """Find the text chunks most similar to the query text."""
        if not hasattr(self, "model"):

            model_path = self.config.embedding_config["embedding_model_name"]
            self.model = get_embedding_model(model_path)

        query_embedding = self.model.encode([query_text])[0]

        similarities = []
        requested_ids = set(text_ids) if text_ids is not None else None
        for text_id, data in self.text_embeddings.items():
            if requested_ids is not None and text_id not in requested_ids:
                continue
            similarity = cosine_similarity([query_embedding], [data["embedding"]])[0][0]
            similarities.append(
                {
                    "text_hash_id": text_id,
                    "similarity": similarity,
                    "title": data["title"],
                    "content": data["content"],
                }
            )

        return similarities

    def text_weight_combine(
        self, sim_raw_text, scene_text_results, path_scene_text, top_k=5
    ):

        sim_ids = (
            [item["text_hash_id"] for item in sim_raw_text] if sim_raw_text else []
        )
        scene_ids = (
            [item["text_hash_id"] for item in scene_text_results]
            if scene_text_results
            else []
        )
        path_ids = (
            [item["text_hash_id"] for item in path_scene_text]
            if path_scene_text
            else []
        )

        scene_ids = flatten_list(scene_ids)

        weight_dict = {}
        for text_id in sim_ids + scene_ids + path_ids:
            weight_dict[text_id] = weight_dict.get(text_id, 0) + 1

        sorted_ids = sorted(
            weight_dict.keys(), key=lambda x: weight_dict[x], reverse=True
        )
        weighted_ids = sorted_ids[:top_k]

        if len(weighted_ids) < top_k:

            weighted_set = set(weighted_ids)
            remaining = {
                "sim": [id for id in sim_ids if id not in weighted_set],
                "scene": [id for id in scene_ids if id not in weighted_set],
                "path": [id for id in path_ids if id not in weighted_set],
            }

            total_remaining = sum(len(lst) for lst in remaining.values())

            max_supplement = total_remaining
            need_supplement = top_k - len(weighted_ids)
            actual_supplement = min(need_supplement, max_supplement)

            if actual_supplement > 0:
                sources = ["path", "scene", "sim"]
                ptr = 0
                supplement_count = 0

                while supplement_count < actual_supplement:
                    current_source = sources[ptr % len(sources)]
                    if remaining[current_source]:

                        sup_id = remaining[current_source].pop(0)
                        weighted_ids.append(sup_id)
                        supplement_count += 1
                    ptr += 1

        final_results = []

        for text_hash_id in weighted_ids[:top_k]:
            text_content = self.get_text(text_hash_id)
            text_title = self.get_text_title(text_hash_id)

            final_results.append(
                {
                    "text_hash_id": text_hash_id,
                    "title": text_title,
                    "weight": weight_dict.get(text_hash_id, 0),
                    "text_content": text_content,
                }
            )

        final_results.sort(key=lambda x: x["weight"], reverse=True)
        return final_results

    def get_semantic_unit_ids(self):
        """Retrieve all semantic_unit node identifiers directly from graph G."""
        valid_semantic_ids = []
        for node_id in self.G.nodes():
            node_type = self.G.nodes[node_id].get("type", "")
            if node_type == "semantic_unit":
                valid_semantic_ids.append(node_id)
        return valid_semantic_ids

    def cosine_similarity(self, vec1, vec2):
        vec1_normalized = vec1 / np.linalg.norm(vec1, axis=1, keepdims=True)
        vec2_normalized = vec2 / np.linalg.norm(vec2, axis=1, keepdims=True)
        return cosine_similarity(vec1_normalized, vec2_normalized)

    def semantic_feature_search(self, query):
        """Search semantic features."""

        if not self.semantic_node_indices:
            return []

        embedding_array = np.array(
            self.config.embedding_client.request(query), dtype=np.float32
        )

        similarities = self.cosine_similarity(
            embedding_array.reshape(1, -1), self.feature_matrix
        )[0]

        top_k = min(self.top_k, len(similarities))
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        entity_results = []
        for idx in top_indices:
            sem_entity_id = self.semantic_node_indices[idx]
            text_hash = self.G.nodes[sem_entity_id]["text_hash_id"]

            if isinstance(text_hash, list):
                text_hash_id = text_hash[0] if text_hash else None
            else:
                text_hash_id = text_hash

            entity_results.append(
                {
                    "entity_id": sem_entity_id,
                    "similarity": float(similarities[idx]),
                    "content": self.G.nodes[sem_entity_id]["context"],
                    "type": self.G.nodes[sem_entity_id]["type"],
                    "text_hash_id": text_hash_id,
                }
            )

        return entity_results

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
            self.feature_matrix = np.vstack(all_embeddings)
        else:
            self.feature_matrix = np.array([])

    def process_text_hash_ids(self, text_hash_ids):
        """Normalize text_hash_ids into a list of cleaned strings."""
        result = []

        if isinstance(text_hash_ids, str):

            if text_hash_ids.startswith("[") and text_hash_ids.endswith("]"):

                try:
                    parsed_list = ast.literal_eval(text_hash_ids)
                    if isinstance(parsed_list, list):
                        text_hash_ids = parsed_list
                    else:

                        text_hash_ids = [
                            tid.strip()
                            for tid in text_hash_ids.split(",")
                            if tid.strip()
                        ]
                except Exception:

                    text_hash_ids = [
                        tid.strip() for tid in text_hash_ids.split(",") if tid.strip()
                    ]
            else:

                text_hash_ids = [
                    tid.strip() for tid in text_hash_ids.split(",") if tid.strip()
                ]

        if isinstance(text_hash_ids, list):

            for tid in text_hash_ids:
                if tid is None:
                    continue

                if isinstance(tid, list):
                    result.extend(self.process_text_hash_ids(tid))
                else:

                    clean_tid = str(tid).strip().strip("[]'\"")
                    if clean_tid:
                        result.append(clean_tid)

        return result

    def get_formatted_context(self, all_paths):
        """Format context from a two dimensional list of paths."""
        paths_text = []

        for path in all_paths:
            node_texts = []

            for hash_id in path:
                try:

                    if hash_id in self.G.nodes:
                        node = self.G.nodes[hash_id]
                        node_text = node.get("context", "")
                        node_texts.append(node_text)
                    else:
                        node_texts.append(f"[Unknown node:{hash_id}]")
                except Exception:

                    node_texts.append(f"[Invalid node:{hash_id}]")

            path_text = ",".join(node_texts)
            paths_text.append(path_text)

        return paths_text

    def answer(self, query: str, retrieval_content, llm_path):

        ans = Answer(query, retrieval_content)

        query = self.config.prompt_manager.answer.format(
            llm_path=llm_path, info=retrieval_content, query=query
        )
        ans.response = self.config.API_client.request({"query": query})

        return ans

    def consistency_evaluation(
        self, question, cdd_path_chunk, cdd_text_chunk, llm_path
    ):
        """Check answer consistency using exact string equality or containment and return a boolean with both cleaned answers."""

        path_only_answer = self.answer(question, cdd_path_chunk, llm_path)
        path_only_clean = self.clean_answer(path_only_answer.response)

        all_context_answer = self.answer(
            question, cdd_path_chunk + cdd_text_chunk, llm_path
        )
        all_context_clean = self.clean_answer(all_context_answer.response)

        exact_match = path_only_clean == all_context_clean

        path_in_all = path_only_clean in all_context_clean and path_only_clean != ""
        all_in_path = all_context_clean in path_only_clean and all_context_clean != ""

        is_consistent = exact_match or path_in_all or all_in_path

        return is_consistent, path_only_clean, all_context_clean


def flatten_list(lst):
    result = []
    for item in lst:
        if isinstance(item, list):
            result.extend(item)
        else:
            result.append(item)
    return result
