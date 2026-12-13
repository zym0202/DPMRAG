from typing import List, Dict
import asyncio
import collections


async def get_entity_match(entity: str, graph) -> tuple:
    """Asynchronously retrieve matching nodes for an entity in a NetworkX graph."""
    loop = asyncio.get_event_loop()

    nodes = await loop.run_in_executor(
        None, lambda: [node for node, attr in graph.nodes(data=True) if node == entity]
    )
    return (entity, nodes)


async def get_entity_matches(entities: List[str], graph) -> Dict[str, List]:
    """Asynchronously retrieve match dictionaries for all entities in a NetworkX graph."""
    tasks = [get_entity_match(entity, graph) for entity in entities]
    results = await asyncio.gather(*tasks)
    return dict(results)


async def explore_neighbors_with_paths(node, depth: int, graph) -> List[List]:
    """Asynchronously explore neighbors to a fixed depth and return all paths in a NetworkX graph."""
    loop = asyncio.get_event_loop()

    def get_paths():
        paths = []
        start_node = tuple(node) if isinstance(node, list) else node
        queue = collections.deque([(start_node, [start_node])])

        while queue:
            current_node, path = queue.popleft()

            if len(path) == depth + 1:
                paths.append(path)
                continue

            neighbors = list(graph.neighbors(current_node))
            for neighbor in neighbors:
                if neighbor not in path:
                    queue.append((neighbor, path + [neighbor]))

        return paths

    paths = await loop.run_in_executor(None, get_paths)

    return paths


async def process_multiple_nodes(nodes: List, depth: int, graph):
    """Explore paths for multiple starting nodes in a NetworkX graph."""
    tasks = []
    for node in nodes:
        task = explore_neighbors_with_paths(node, depth, graph)
        tasks.append(task)

    all_paths = await asyncio.gather(*tasks)

    result = {}
    for node, paths in zip(nodes, all_paths):
        result[node] = paths

    return result
