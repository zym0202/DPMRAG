from utils.json_utils import safe_extract_json
from itertools import islice
from config.exploration import select_key_matches
from LLM.local_embedding import get_embedding_model
from .get_path_nwx import asyncio, get_entity_matches, process_multiple_nodes
from sentence_transformers import util
import networkx as nx
import torch


def scene_path_explore_opt(all_config, graph, orig_query, key_entity, su_fea, su_idx):

    occur_paths, su_list = asyncio.run(
        key_su_path_processing(
            all_config, graph, orig_query, key_entity, su_fea, su_idx
        )
    )

    return occur_paths, su_list


async def key_su_path_processing(
    all_config, graph, query, selected_matches, su_fea, su_idx
):

    if len(selected_matches) == 2:
        tasks = []
        one_path_list, another_path_list = [], []

        for key_entity_id, matched_nodes in selected_matches.items():
            nodes_dict = {node_id: [node_id] for node_id in matched_nodes}
            task = process_multiple_nodes(nodes_dict, all_config.exploration.hop, graph)
            tasks.append(task)

        results = await asyncio.gather(*tasks)

        for i, result in enumerate(results):
            entity_paths = extract_paths_from_result(result)
            if i == 0:
                one_path_list.extend(entity_paths)
            elif i == 1:
                another_path_list.extend(entity_paths)

        cooccur_paths_enclose = key_entity_rely_explore(
            selected_matches, graph, all_config.exploration.candidate_limit
        )
        cooccur_paths_enclose = limit_path_length(
            cooccur_paths_enclose, all_config.exploration.cooccurrence_limit()
        )
        if len(cooccur_paths_enclose) > all_config.exploration.topk:
            cooccur_paths_enclose = fuzzy_path_select(
                graph,
                query,
                None,
                cooccur_paths_enclose,
                top_k=all_config.exploration.topk,
            )

        key1_su_nodes = extract_nodes_by_type(
            one_path_list,
            graph,
            mode="extract",
            node_type="semantic_unit",
            target_position=-1,
        )

        key2_su_nodes = extract_nodes_by_type(
            another_path_list,
            graph,
            mode="extract",
            node_type="semantic_unit",
            target_position=-1,
        )

        insert_su_nodes = set(key1_su_nodes) & set(key2_su_nodes)
        insert_su_nodes = list(insert_su_nodes)

        key1_additional_nodes = []
        candidate_key1_nodes = list(set(key1_su_nodes) - set(insert_su_nodes))
        if candidate_key1_nodes:

            key1_additional_nodes = fuzzy_path_select(
                graph, query, None, candidate_key1_nodes, top_k=1
            )

        elif one_path_list:
            key1_node = one_path_list[0][0]
            key1_nodes_text = get_paths_text_only([[key1_node]], graph)
            key1_additional_nodes = su_fuzzy_path_select(
                key1_nodes_text, su_fea, su_idx, 1
            )

        if cooccur_paths_enclose or insert_su_nodes:

            if insert_su_nodes and len(insert_su_nodes) < all_config.exploration.topk:
                needed_count = all_config.exploration.topk - len(insert_su_nodes)
                candidate_key2_nodes = list(set(key2_su_nodes) - set(insert_su_nodes))

                if candidate_key2_nodes:

                    additional_nodes = fuzzy_path_select(
                        graph, query, None, candidate_key2_nodes, top_k=needed_count
                    )

                    insert_su_nodes = (
                        list(insert_su_nodes) + additional_nodes + key1_additional_nodes
                    )

                else:
                    key2_node = another_path_list[0][0]
                    key2_nodes_text = get_paths_text_only([[key2_node]], graph)
                    additional_nodes = su_fuzzy_path_select(
                        key2_nodes_text, su_fea, su_idx, needed_count
                    )
                    insert_su_nodes = (
                        list(insert_su_nodes) + additional_nodes + key1_additional_nodes
                    )

            elif not insert_su_nodes:

                insert_su_nodes = fuzzy_path_select(
                    graph, query, None, key2_su_nodes, top_k=all_config.exploration.topk
                )
                insert_su_nodes = insert_su_nodes + key1_additional_nodes
            else:

                insert_su_nodes = list(insert_su_nodes)[: all_config.exploration.topk]

            topk_su = fuzzy_path_select(
                graph, query, None, insert_su_nodes, top_k=all_config.exploration.topk
            )

            if cooccur_paths_enclose:
                all_path = cooccur_paths_enclose + [topk_su]
                return all_path, topk_su
            else:

                if one_path_list and another_path_list:
                    key1_node = one_path_list[0][0]
                    key2_node = another_path_list[0][0]
                    new_path = [key1_node, key2_node]
                    all_path = [new_path] + [topk_su]
                    return all_path, topk_su
                else:
                    return topk_su, topk_su
        else:
            return [], []

    return [], []


def extract_nodes_by_type(
    paths,
    graph,
    mode="filter",
    condition_func=None,
    node_type="semantic_unit",
    target_position=-1,
    skip_first=True,
    exclude_type=False,
):
    """Filter paths or extract nodes. In filter mode, apply condition_func. In extract mode, select node_type at target_position, where negative one selects the last node and zero selects the first. Use skip_first to omit the first node and exclude_type to invert the type selection."""

    if mode == "filter":

        if condition_func is None:

            condition_func = lambda path, graph: (
                path
                and path[-1] in graph.nodes
                and graph.nodes[path[-1]].get("type") == node_type
            )
        return [path for path in paths if condition_func(path, graph)]

    elif mode == "extract":

        seen_nodes = set()
        extracted_nodes = []

        for path in paths:
            if not path:
                continue

            if skip_first and len(path) > 1:
                start_index = 1
            else:
                start_index = 0

            if target_position == -1 and len(path) > 0:

                indices_to_check = [len(path) - 1]
            elif 0 <= target_position < len(path):

                indices_to_check = [target_position]
            else:

                indices_to_check = range(start_index, len(path))

            for i in indices_to_check:
                element = path[i]
                if element not in graph.nodes:
                    continue

                node_data = graph.nodes[element]
                current_type = node_data.get("type")

                if exclude_type:
                    if current_type != node_type and element not in seen_nodes:
                        seen_nodes.add(element)
                        extracted_nodes.append(element)
                else:
                    if current_type == node_type and element not in seen_nodes:
                        seen_nodes.add(element)
                        extracted_nodes.append(element)

        return extracted_nodes


def path_explore_single(
    all_config,
    graph,
    query,
    top_rel_entity,
    top_k,
    hop,
):
    max_len = all_config.exploration.candidate_limit

    expand_paths = []

    entities_to_process = {}

    if isinstance(top_rel_entity, dict):
        entities_to_process = top_rel_entity
    elif isinstance(top_rel_entity, str):
        entities_to_process = {0: [top_rel_entity]}

    for q_entity_id, q_matched_nodes in entities_to_process.items():
        if not q_matched_nodes:
            continue

        g_nodes = asyncio.run(get_entity_matches(q_matched_nodes, graph))
        all_neighbors_path = asyncio.run(process_multiple_nodes(g_nodes, hop, graph))

        if isinstance(all_neighbors_path, dict):

            for path_list in all_neighbors_path.values():
                if isinstance(path_list, list):
                    expand_paths.extend(path_list)
        else:
            expand_paths.append(all_neighbors_path)

    if len(expand_paths) > max_len:

        shallow_filtered_paths = fuzzy_path_select(
            graph, query, None, expand_paths, max_len
        )
        depth_filtered_paths = asyncio.run(
            open_path_select(
                all_config, graph, query, None, shallow_filtered_paths, top_k=top_k
            )
        )
    else:
        depth_filtered_paths = asyncio.run(
            open_path_select(all_config, graph, query, None, expand_paths, top_k=top_k)
        )

    all_paths = depth_filtered_paths

    paths_text_list = get_paths_text_only(all_paths, graph)

    if not all_paths:
        return [], []
    else:
        return all_paths, paths_text_list


def path_explore_multi(
    all_config,
    graph,
    orig_query,
    LLM_indicator_dict,
    top_rel_entity,
    top_k,
    hop,
):

    matches = {}

    for q_entity_id, node_ids in top_rel_entity.items():

        flat_nodes = []

        for node_id in node_ids:
            node_data = asyncio.run(get_entity_matches([node_id], graph))
            if node_data:

                for node_dict in node_data:
                    if isinstance(node_dict, dict):
                        for hash_id, id_list in node_dict.items():
                            if isinstance(id_list, list):
                                flat_nodes.extend(id_list)
                            else:
                                flat_nodes.append(id_list)
                    else:
                        flat_nodes.append(node_dict)
        matches[q_entity_id] = list(set(flat_nodes))

    selected_matches = select_key_matches(
        matches,
        LLM_indicator_dict["replaced_keys"],
        len(LLM_indicator_dict["entities"]),
    )

    remaining_matches = {
        key: value for key, value in matches.items() if key not in selected_matches
    }

    key_center_paths, single_paths = asyncio.run(
        key_entity_path_processing(
            all_config,
            graph,
            orig_query,
            remaining_matches,
            selected_matches,
            LLM_indicator_dict,
            top_k=top_k,
        )
    )

    ind_path_list = LLM_indicator_dict["replaced_paths"]

    id_record = LLM_indicator_dict["id_mapping"]

    ind_path_list_sort = sorted(ind_path_list, key=lambda x: len(x))
    short_plan_paths, lang_plan_paths, path_mapping = classify_paths_with_mapping(
        ind_path_list_sort, short_hops=all_config.exploration.short_plan_hops
    )

    short_path_results = {}
    all_main_find_paths = []
    all_short_find_paths = []
    all_neighbors_paths = {}
    for q_entity_id, q_matched_nodes in matches.items():
        q_matched_nodes_dict = {node_id: [node_id] for node_id in q_matched_nodes}
        neighbors_path = asyncio.run(
            process_multiple_nodes(q_matched_nodes_dict, hop, graph)
        )
        all_paths_for_entity = []
        for paths in neighbors_path.values():
            all_paths_for_entity.extend(paths)

        all_neighbors_paths[q_entity_id] = all_paths_for_entity

    for j in range(len(short_plan_paths)):
        plan_path = short_plan_paths[j]
        every_path = main_short_explore(
            all_config,
            graph,
            plan_path,
            all_neighbors_paths,
            id_record,
            matches,
            top_rel_entity,
            all_config.exploration.branch_topk,
        )

        short_path_key = tuple(plan_path)
        short_path_results[short_path_key] = every_path

        if every_path:
            top1_path = every_path[0]
            all_short_find_paths.append(top1_path)

    if lang_plan_paths:
        for j in range(len(lang_plan_paths)):
            long_path = lang_plan_paths[j]

            original_short_paths = get_original_short_path(long_path, path_mapping)

            ori_open_path = []
            if original_short_paths:

                for short_path in original_short_paths:
                    short_path_key = tuple(short_path)
                    if short_path_key in short_path_results:

                        ori_open_path.extend(short_path_results[short_path_key])

            every_path = main_long_explore(
                all_config,
                graph,
                long_path,
                ori_open_path,
                id_record,
                matches,
                top_rel_entity,
                all_config.exploration.branch_topk,
            )

            if every_path:
                top1_path = every_path[0]
                all_main_find_paths.append(top1_path)
        com_paths = all_short_find_paths + all_main_find_paths
    else:
        com_paths = all_short_find_paths

    multi_find_paths = remove_duplicate_paths(com_paths)

    if multi_find_paths:
        all_filter_paths = asyncio.run(
            multi_weighted_path_selection(
                all_config,
                graph,
                multi_find_paths,
                orig_query,
                LLM_indicator_dict,
                top_rel_entity,
                ind_path_list,
                top_k=top_k,
            )
        )
    else:
        all_filter_paths = []

    all_find_paths = key_center_paths + all_filter_paths

    final_paths_text = get_paths_text_only(all_find_paths, graph)

    return all_find_paths, final_paths_text


def remove_duplicate_paths(paths):
    """Deduplicate list based paths by their nodes."""
    seen = set()
    unique_paths = []

    for path in paths:

        path_key = tuple(path)
        if path_key not in seen:
            seen.add(path_key)
            unique_paths.append(path)

    return unique_paths


def main_short_explore(
    all_config,
    graph,
    q_path,
    open_paths_dict,
    q_path_id,
    top_related_eid,
    top_rel_entity,
    top_k,
):
    all_found_paths = []

    max_len = all_config.exploration.intermediate_limit

    entities_in_path = [item for item in q_path if item.startswith("e")]

    if len(entities_in_path) < 2:
        return []

    q_path_text = " ".join([q_path_id.get(node, node) for node in q_path])

    cooccur_paths = []
    open_paths = []
    processed_pairs = set()

    all_entity_relations = {}
    for entity in entities_in_path:
        related_nodes = top_related_eid.get(entity, [])
        all_entity_relations[entity] = related_nodes

        if entity in open_paths_dict:

            node_paths = open_paths_dict[entity]
            open_paths.extend(node_paths)
        else:
            print(f"Warning: entity {entity} is missing from open_paths_dict")

    all_related_nodes = []
    for nodes in all_entity_relations.values():
        all_related_nodes.extend(nodes)

    unique_nodes = list(set(all_related_nodes))

    for i in range(len(unique_nodes)):
        for j in range(i + 1, len(unique_nodes)):
            node1 = unique_nodes[i]
            node2 = unique_nodes[j]

            if node1 == node2:
                continue

            pair_key = tuple(sorted([node1, node2]))
            if pair_key in processed_pairs:
                continue

            processed_pairs.add(pair_key)

            try:
                paths_between = list(
                    islice(
                        nx.all_shortest_paths(graph, node1, node2),
                        all_config.exploration.candidate_limit,
                    )
                )

                cooccur_paths.extend(
                    [
                        p
                        for p in paths_between
                        if len(p) <= all_config.exploration.cooccurrence_limit(q_path)
                    ]
                )

            except nx.NetworkXNoPath:
                continue
            except nx.NodeNotFound as e:
                print(f"Node lookup failed: {e}")
                continue

    cooccur_paths = remove_duplicate_paths(cooccur_paths) if cooccur_paths else []
    open_paths = remove_duplicate_paths(open_paths) if open_paths else []

    if not cooccur_paths:

        shallow_filtered_paths = fuzzy_path_select(
            graph, q_path_text, None, open_paths, max_len
        )
        depth_filtered_paths = asyncio.run(
            multi_weighted_path_selection(
                all_config,
                graph,
                shallow_filtered_paths,
                q_path_text,
                None,
                top_rel_entity,
                q_path,
                top_k=top_k,
            )
        )
        all_found_paths = depth_filtered_paths

    elif len(cooccur_paths) > max_len:

        shallow_filtered_paths = fuzzy_path_select(
            graph, q_path_text, None, cooccur_paths, max_len
        )
        depth_filtered_paths = asyncio.run(
            multi_weighted_path_selection(
                all_config,
                graph,
                shallow_filtered_paths,
                q_path_text,
                None,
                top_rel_entity,
                q_path,
                top_k=top_k,
            )
        )
        all_found_paths = depth_filtered_paths

    elif len(cooccur_paths) < top_k:

        need_count = top_k - len(cooccur_paths)

        shallow_filtered_paths = fuzzy_path_select(
            graph, q_path_text, None, open_paths, max_len
        )
        depth_filtered_paths = asyncio.run(
            multi_weighted_path_selection(
                all_config,
                graph,
                shallow_filtered_paths,
                q_path_text,
                None,
                top_rel_entity,
                q_path,
                top_k=need_count,
            )
        )
        all_found_paths = cooccur_paths + depth_filtered_paths
    else:

        all_found_paths = cooccur_paths[:top_k]

    return all_found_paths


def main_long_explore(
    all_config,
    graph,
    q_path,
    ori_open_path,
    q_path_id,
    top_related_eid,
    top_rel_entity,
    top_k,
):
    all_found_paths = []

    exp_hop = all_config.exploration.effective_hop(q_path)
    path_node_limit = all_config.exploration.cooccurrence_limit(q_path)
    max_len = all_config.exploration.intermediate_limit

    entities_in_path = [item for item in q_path if item.startswith("e")]

    if len(entities_in_path) < 2:
        return []

    q_path_text = " ".join([q_path_id.get(node, node) for node in q_path])

    cooccur_paths = []
    open_paths = ori_open_path or []

    start_ent = entities_in_path[0]
    target_ent = entities_in_path[-1]
    start_nodes = top_related_eid.get(start_ent, [])
    target_nodes = top_related_eid.get(target_ent, [])

    if not start_nodes or not target_nodes:
        open_paths = explore_k_steps_from_paths(
            graph,
            ori_open_path,
            k=exp_hop,
            max_paths=all_config.exploration.candidate_limit,
        )
    else:

        for start_node in start_nodes:
            for target_node in target_nodes:
                try:
                    paths_between = list(
                        islice(
                            nx.all_shortest_paths(graph, start_node, target_node),
                            all_config.exploration.candidate_limit,
                        )
                    )

                    cooccur_paths.extend(
                        [p for p in paths_between if len(p) <= path_node_limit]
                    )

                except nx.NetworkXNoPath:
                    continue
                except nx.NodeNotFound as e:
                    print(f"Node lookup failed: {e}")
                    continue

        open_paths = explore_k_steps_from_paths(
            graph,
            ori_open_path,
            k=exp_hop,
            max_paths=all_config.exploration.candidate_limit,
        )

    cooccur_paths = remove_duplicate_paths(cooccur_paths) if cooccur_paths else []
    open_paths = remove_duplicate_paths(open_paths) if open_paths else []

    if not cooccur_paths:

        shallow_filtered_paths = fuzzy_path_select(
            graph, q_path_text, None, open_paths, max_len
        )
        depth_filtered_paths = asyncio.run(
            multi_weighted_path_selection(
                all_config,
                graph,
                shallow_filtered_paths,
                q_path_text,
                None,
                top_rel_entity,
                q_path,
                top_k=top_k,
            )
        )
        all_found_paths = depth_filtered_paths

    elif len(cooccur_paths) > max_len:

        shallow_filtered_paths = fuzzy_path_select(
            graph, q_path_text, None, cooccur_paths, max_len
        )
        depth_filtered_paths = asyncio.run(
            multi_weighted_path_selection(
                all_config,
                graph,
                shallow_filtered_paths,
                q_path_text,
                None,
                top_rel_entity,
                q_path,
                top_k=top_k,
            )
        )
        all_found_paths = depth_filtered_paths

    elif len(cooccur_paths) < top_k:

        need_count = top_k - len(cooccur_paths)

        shallow_filtered_paths = fuzzy_path_select(
            graph, q_path_text, None, open_paths, max_len
        )
        depth_filtered_paths = asyncio.run(
            multi_weighted_path_selection(
                all_config,
                graph,
                shallow_filtered_paths,
                q_path_text,
                None,
                top_rel_entity,
                q_path,
                top_k=need_count,
            )
        )
        all_found_paths = cooccur_paths + depth_filtered_paths
    else:

        all_found_paths = cooccur_paths[:top_k]

    return all_found_paths


async def precision_path_select(
    all_config, graph, query, orig_LLM_paths, orig_kg_paths, top_k=5, batch_size=None
):
    """Asynchronously rank paths by the similarity of their text to the query."""
    if orig_LLM_paths:
        try:
            llm_paths = orig_LLM_paths["paths"][-1]
        except (IndexError, KeyError):
            llm_paths = []
    else:
        llm_paths = []

    kg_paths = get_paths_text_only(orig_kg_paths, graph, list_only=True)

    batch_size = batch_size or all_config.exploration.score_batch_size
    scored_paths = []
    for i in range(0, len(kg_paths), batch_size):
        batch_end = min(i + batch_size, len(kg_paths))
        batch_paths = kg_paths[i:batch_end]
        batch_indices = list(range(i, batch_end))

        batch_results = await score_multi_path(
            all_config, query, llm_paths, batch_paths, batch_indices
        )
        scored_paths.extend(batch_results)

    enhanced_scores = []
    for (path_id, score) in scored_paths:
        original_path = orig_kg_paths[path_id]

        if len(original_path) > all_config.exploration.long_path_score_threshold:
            score += all_config.exploration.long_path_score_bonus
        enhanced_scores.append((path_id, score))

    enhanced_scores.sort(key=lambda x: x[1], reverse=True)
    top_k_indices = [idx for idx, score in enhanced_scores[:top_k]]

    top_k_paths = [orig_kg_paths[i] for i in top_k_indices]

    return top_k_paths


async def score_multi_path(all_config, query, llm_paths, kg_paths, path_indices):
    """Score a batch of candidate paths."""
    max_retries = all_config.exploration.score_retries

    for retry in range(max_retries):
        try:

            query_reqs = all_config.prompt_manager.path_select_score.format(
                question=query,
                llm_path=llm_paths,
                kg_path=kg_paths,
                length=len(kg_paths),
            )

            response_str = all_config.API_client.request(
                {
                    "query": query_reqs,
                    "response_format": all_config.prompt_manager.path_select_score_json,
                }
            )

            if isinstance(response_str, str):

                score_data = safe_extract_json(response_str)
                if not isinstance(score_data, dict):
                    raise ValueError("Unable to parse path scores as a JSON object")

                scores = score_data.get("scores", [])

                if len(scores) == len(kg_paths):

                    return [(path_indices[i], scores[i]) for i in range(len(scores))]
                else:
                    print(
                        f"Attempt {retry + 1}: score count mismatch; expected {len(kg_paths)}, got {len(scores)}"
                    )

                    if retry == max_retries - 1:
                        print("Maximum retries reached; using default scores")
                        return [(idx, 0) for idx in path_indices]

                    continue

            else:
                raise ValueError("Response must be a string")

        except Exception as e:
            print(f"Batch scoring attempt {retry + 1} failed: {e}")
            if retry == max_retries - 1:

                return [(idx, 0) for idx in path_indices]


def su_fuzzy_path_select(query, su_fea, su_idx, top_k=5):

    model = get_embedding_model()

    query_embedding = model.encode(query, convert_to_tensor=True)

    su_fea_tensor = (
        torch.tensor(su_fea, dtype=torch.float32)
        if not isinstance(su_fea, torch.Tensor)
        else su_fea
    )
    su_fea_tensor = su_fea_tensor.to(query_embedding.device)

    similarities = torch.cosine_similarity(query_embedding, su_fea_tensor, dim=1)

    top_indices = torch.topk(similarities, min(top_k, len(similarities))).indices
    selected_su_ids = [su_idx[i] for i in top_indices if i < len(su_idx)]

    return selected_su_ids


def fuzzy_path_select(
    graph, query, orig_LLM_paths, orig_kg_paths, top_k=5, use_llm_embedding=False
):

    """Rank paths by node embedding similarity to the query. If use_llm_embedding is enabled, also use the planned path embeddings as a reference."""

    model = get_embedding_model()

    llm_paths = orig_LLM_paths["paths"] if orig_LLM_paths is not None else []
    kg_paths = get_paths_text_only(orig_kg_paths, graph)

    if not kg_paths:
        print("Warning: no graph paths available; returning an empty result")
        return []

    if use_llm_embedding and (not llm_paths or not llm_paths[0]):
        print("Warning: no planned paths; using query similarity only")
        use_llm_embedding = False

    longest_texts = []

    if use_llm_embedding:
        max_length = max(len(path) for path in llm_paths)
        longest_items = [path for path in llm_paths if len(path) == max_length]

        longest_texts = [" ".join(path).strip() for path in longest_items]

        if not longest_texts:
            print("Warning: planned path text is empty; using query similarity only")
            use_llm_embedding = False

    try:

        query_embedding = model.encode([query])
        candidate_embeddings = model.encode(
            kg_paths, batch_size=128, show_progress_bar=False
        )

        if len(query_embedding) == 0 or len(candidate_embeddings) == 0:
            print("Warning: embeddings are empty; returning fallback paths")
            return orig_kg_paths[:top_k] if orig_kg_paths else []

        query_embedding = torch.tensor(query_embedding)
        candidate_embeddings = torch.tensor(candidate_embeddings)

        query_similarities = util.pytorch_cos_sim(candidate_embeddings, query_embedding)
        query_similarities = query_similarities.flatten()

        if use_llm_embedding:
            llm_embeddings = model.encode(
                longest_texts, batch_size=128, show_progress_bar=False
            )

            if len(llm_embeddings) == 0:
                print(
                    "Warning: planned path embeddings are empty; using query similarity only"
                )
                combined_scores = query_similarities
            else:
                llm_embeddings = torch.tensor(llm_embeddings)
                llm_similarities = util.pytorch_cos_sim(
                    candidate_embeddings, llm_embeddings
                )
                llm_avg_similarities = torch.mean(llm_similarities, dim=1)
                combined_scores = query_similarities + llm_avg_similarities
        else:

            combined_scores = query_similarities

        sorted_indices = torch.argsort(combined_scores, descending=True)
        sorted_kg_paths = [orig_kg_paths[i] for i in sorted_indices]
        top_k_paths = sorted_kg_paths[:top_k]

        return top_k_paths

    except Exception as e:
        print(f"Similarity calculation failed: {e}; returning fallback paths")
        return orig_kg_paths[:top_k] if orig_kg_paths else []


async def multi_weighted_path_selection(
    all_config,
    graph,
    total_paths,
    query,
    LLM_ind_dict,
    top_rel_entity,
    llm_paths,
    top_k=3,
):
    """Combine three weighting methods to select the best paths."""
    if len(total_paths) <= top_k:
        return total_paths

    text_precision_path = await precision_path_select(
        all_config, graph, query, LLM_ind_dict, total_paths, top_k
    )

    return text_precision_path


def extract_all_paths(paths_dict_list):
    """Extract all paths from a list of dictionaries."""
    all_paths = []
    for path_dict in paths_dict_list:
        for paths_list in path_dict.values():
            all_paths.extend(paths_list)
    return all_paths


def get_paths_text_only(all_found_paths, graph, list_only=False):
    """Convert lists of path nodes to text strings."""

    if (
        isinstance(all_found_paths, list)
        and all_found_paths
        and isinstance(all_found_paths[0], dict)
    ):
        all_found_paths = extract_all_paths(all_found_paths)

    paths_text = []
    paths_text_list = []

    for path_nodes in all_found_paths:
        node_texts = []

        for node in path_nodes:
            try:
                node_attr = graph.nodes[node]
                node_text = node_attr.get("context", node_attr.get("text", str(node)))
                node_texts.append(node_text)
            except Exception:
                node_texts.append(f"[Unknown node:{node}]")

        if list_only:
            paths_text_list.append(node_texts)
        else:
            path_text = ",".join(node_texts)
            paths_text.append(path_text)

    return paths_text_list if list_only else paths_text


async def open_path_select(
    all_config, graph, query, LLM_ind_dict, total_paths, top_k, batch_size=None
):
    """Select paths precisely using semantic units and batched scoring."""
    if LLM_ind_dict:
        try:
            llm_paths = LLM_ind_dict["paths"][-1]
        except (IndexError, KeyError):
            llm_paths = []
    else:
        llm_paths = []

    if not total_paths or len(total_paths) <= top_k:
        print(
            f"Path count ({len(total_paths) if total_paths else 0}) does not exceed top_k ({top_k}); returning all paths"
        )
        return total_paths if total_paths else []

    kg_paths = get_paths_text_only(total_paths, graph, list_only=True)

    batch_size = batch_size or all_config.exploration.score_batch_size
    scored_paths = []
    for i in range(0, len(kg_paths), batch_size):
        batch_end = min(i + batch_size, len(kg_paths))
        batch_paths = kg_paths[i:batch_end]
        batch_indices = list(range(i, batch_end))

        batch_results = await score_multi_path(
            all_config, query, llm_paths, batch_paths, batch_indices
        )
        scored_paths.extend(batch_results)

    scored_paths.sort(key=lambda x: x[1], reverse=True)
    top_k_indices = [idx for idx, score in scored_paths[:top_k]]

    top_k_paths = [total_paths[i] for i in top_k_indices]

    return top_k_paths


async def key_entity_path_processing(
    all_config,
    graph,
    query,
    remain_matches,
    selected_matches,
    LLM_ore_id,
    top_k=5,
):
    max_len = all_config.exploration.candidate_limit
    single_paths = []
    exp_len = all_config.exploration.hop

    tasks = []
    for key_entity_id, matched_nodes in selected_matches.items():
        nodes_dict = {node_id: [node_id] for node_id in matched_nodes}
        task = process_multiple_nodes(nodes_dict, exp_len, graph)
        tasks.append(task)

    results = await asyncio.gather(*tasks)

    for i, result in enumerate(results):
        entity_paths = extract_paths_from_result(result)
        single_paths.extend(entity_paths)

    unique_paths = remove_duplicate_paths(single_paths)

    cooccur_paths_enclose = key_entity_rely_explore(
        selected_matches, graph, all_config.exploration.candidate_limit
    )

    planned_paths = LLM_ore_id.get("paths", []) if LLM_ore_id else []
    longest_plan = max(planned_paths, key=len, default=[])
    cooccur_paths_enclose = limit_path_length(
        cooccur_paths_enclose, all_config.exploration.cooccurrence_limit(longest_plan)
    )

    if not cooccur_paths_enclose:

        shallow_filtered_paths = fuzzy_path_select(
            graph, query, LLM_ore_id, single_paths, max_len
        )
        depth_filtered_paths = await open_path_select(
            all_config, graph, query, LLM_ore_id, shallow_filtered_paths, top_k
        )
        filtered_paths = depth_filtered_paths

    elif len(cooccur_paths_enclose) < top_k:

        need_count = top_k - len(cooccur_paths_enclose)
        shallow_filtered_paths = fuzzy_path_select(
            graph, query, LLM_ore_id, single_paths, max_len
        )
        depth_filtered_paths = await open_path_select(
            all_config, graph, query, LLM_ore_id, shallow_filtered_paths, need_count
        )
        filtered_paths = cooccur_paths_enclose + depth_filtered_paths

    elif len(cooccur_paths_enclose) > max_len:

        remain_paths = fast_screen(remain_matches, cooccur_paths_enclose)
        shallow_filtered_paths = fuzzy_path_select(
            graph, query, LLM_ore_id, remain_paths, max_len
        )
        depth_filtered_paths = await open_path_select(
            all_config, graph, query, LLM_ore_id, shallow_filtered_paths, top_k
        )
        filtered_paths = depth_filtered_paths

    else:

        filtered_paths = await open_path_select(
            all_config, graph, query, LLM_ore_id, cooccur_paths_enclose, top_k
        )

    return filtered_paths, unique_paths


def extract_paths_from_result(result):
    """Extract all paths from the results."""
    paths = []
    if isinstance(result, dict):

        for path_list in result.values():
            if isinstance(path_list, list):
                paths.extend(path_list)
            else:
                paths.append(path_list)
    elif isinstance(result, list):
        paths.extend(result)
    return paths


def key_entity_rely_explore(selected_matches, nx_G, max_paths=50):
    all_found_paths = []

    entities = list(selected_matches.keys())
    for i in range(len(entities) - 1):
        ent1 = entities[i]
        ent2 = entities[i + 1]

        all_nodes1 = selected_matches.get(ent1, [])
        all_nodes2 = selected_matches.get(ent2, [])

        for node1 in all_nodes1:
            for node2 in all_nodes2:
                if node1 == node2:
                    continue
                try:
                    paths_between = list(
                        islice(nx.all_shortest_paths(nx_G, node1, node2), max_paths)
                    )

                    for p in paths_between:
                        path_hash_ids = [node for node in p]
                        all_found_paths.append(path_hash_ids)
                except nx.NetworkXNoPath:
                    continue
                except nx.NodeNotFound as e:
                    print(f"Node lookup failed: {e}")
                    continue

    return all_found_paths


def fast_screen(key_entity, path_list):
    filtered_paths = []
    for path in path_list:

        path_nodes = set(path)
        select_match_nodes = set()
        for nodes in key_entity.values():
            select_match_nodes.update(nodes)

        if path_nodes & select_match_nodes:
            filtered_paths.append(path)
    return filtered_paths


def limit_path_length(paths, max_length):
    filtered_paths = []
    for path in paths:
        if len(path) <= max_length:
            filtered_paths.append(path)

    return filtered_paths


def explore_k_steps(graph, current_node, k, visited=None, max_paths=50):
    """Return bounded, cycle-free paths within the requested hop limit."""
    if visited is None:
        visited = set()

    k_step_paths = []

    if k == 0:
        return [[current_node]]
    if k < 0:
        raise ValueError("k must not be negative")

    new_visited = visited.copy()
    new_visited.add(current_node)

    neighbors = list(graph.neighbors(current_node))

    for neighbor in neighbors:
        if neighbor not in new_visited:
            k_step_paths.append([current_node, neighbor])
            if len(k_step_paths) >= max_paths:
                return k_step_paths
            if k == 1:
                continue
            sub_paths = explore_k_steps(
                graph,
                neighbor,
                k - 1,
                new_visited.copy(),
                max_paths - len(k_step_paths),
            )

            for sub_path in sub_paths:
                full_path = [current_node] + sub_path
                k_step_paths.append(full_path)
                if len(k_step_paths) >= max_paths:
                    return k_step_paths

    return k_step_paths


def explore_k_steps_from_paths(graph, paths_list, k, max_paths=50):
    """Extend path endpoints within the hop limit and candidate budget."""
    extended_paths = []

    for path in paths_list:
        if not path:
            continue

        breakpoint_node = path[-1]

        original_nodes = set(path)

        k_step_paths = explore_k_steps(
            graph, breakpoint_node, k=k, visited=original_nodes, max_paths=max_paths
        )

        for step_path in k_step_paths:
            if len(step_path) > 1:
                new_path = list(path) + list(step_path[1:])

                if len(set(new_path)) == len(new_path):
                    extended_paths.append(new_path)
                    if len(extended_paths) >= max_paths:
                        return extended_paths

    return extended_paths


def classify_paths_with_mapping(paths, short_hops=1):
    """Classify paths by containment. Return short_paths, long_paths, and path_mapping, which maps each long path to the short paths it contains."""
    if not paths:
        return [], [], {}

    short_paths = []
    long_paths = []
    path_mapping = {}

    for path in paths:
        if (len(path) - 1) // 2 <= short_hops:
            short_paths.append(path)

    for path in paths:
        if (len(path) - 1) // 2 > short_hops:

            contained_shorts = []
            for short_p in short_paths:
                if len(short_p) < len(path) and all(node in path for node in short_p):
                    contained_shorts.append(short_p)

            if contained_shorts:
                long_paths.append(path)

                path_mapping[tuple(path)] = contained_shorts
            else:
                short_paths.append(path)

    return short_paths, long_paths, path_mapping


def get_original_short_path(long_path, path_mapping):
    """Retrieve the original short paths associated with a long path."""

    long_path_tuple = tuple(long_path)
    return path_mapping.get(long_path_tuple, [])
