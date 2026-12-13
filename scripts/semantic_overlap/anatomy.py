"""Fixed category IDs and unit-edge anatomical topology for the visual pilot."""
from collections import deque

CATEGORIES = ("head", "neck", "torso", "hindquarters", "foreleg", "hind leg", "tail")
EDGES = (("head", "neck"), ("neck", "torso"), ("torso", "hindquarters"),
         ("hindquarters", "tail"), ("torso", "foreleg"), ("hindquarters", "hind leg"))


def shortest_paths():
    neighbors = {name: [] for name in CATEGORIES}
    for a, b in EDGES:
        neighbors[a].append(b)
        neighbors[b].append(a)
    rows = []
    for source in CATEGORIES:
        distances = {source: 0}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for other in neighbors[node]:
                if other not in distances:
                    distances[other] = distances[node] + 1
                    queue.append(other)
        rows.append(tuple(distances[name] for name in CATEGORIES))
    return tuple(rows)


DISTANCES = shortest_paths()
