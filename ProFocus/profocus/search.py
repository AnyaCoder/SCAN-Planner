"""Online waypoint tree and branch-diverse ranking (ProFocus §3.3)."""

from collections import Counter
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import hypot, inf
from typing import Optional


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float
    yaw: float
    ground_z: Optional[float] = None

    def distance(self, other):
        return hypot(self.x - other.x, self.y - other.y)


@dataclass
class Waypoint:
    id: str
    pose: Pose
    parent: str = None
    quality: float = 0.0
    visits: int = 0
    children: list = field(default_factory=list)
    evidence: str = ""
    context: dict = field(default_factory=dict)
    observed_pose: Optional[Pose] = None


class SearchTree:
    def __init__(self, origin, merge_radius=0.45):
        self.root = Waypoint("W0", origin)
        self.root.observed_pose = origin
        self.nodes = {self.root.id: self.root}
        # Rediscovered waypoints can connect branches without changing the search tree.
        self.graph = {self.root.id: {}}
        self.merge_radius = merge_radius

    def match(self, pose):
        def distance(node):
            if node.observed_pose is None:
                return pose.distance(node.pose)
            return min(pose.distance(node.pose), pose.distance(node.observed_pose))

        nearest = min(self.nodes.values(), key=distance)
        return nearest if distance(nearest) < self.merge_radius else None

    def discover(self, current, exits):
        new = []
        for pose, length in exits:
            known = self.match(pose)
            if known is not None:
                if known is not current:
                    self.connect(current, known, length)
                continue
            match = min(new, key=lambda node: pose.distance(node.pose), default=None)
            if match is not None and pose.distance(match.pose) < self.merge_radius:
                continue
            node_id = f"W{len(self.nodes) + len(new)}"
            child = Waypoint(node_id, pose, current.id)
            new.append(child)
            self.connect(current, child, length)
        return new

    def connect(self, first, second, length):
        self.graph[first.id][second.id] = length
        self.graph.setdefault(second.id, {})

    def expand(self, current, children):
        for child in children:
            self.nodes[child.id] = child
            current.children.append(child.id)
        reward = sum(node.quality for node in children) / len(children) if children else current.quality
        for node in self.path(current):
            node.visits += 1
            node.quality += (reward - node.quality) / node.visits

    def path(self, node):
        path = [node]
        while node.parent is not None:
            node = self.nodes[node.parent]
            path.append(node)
        return list(reversed(path))

    def shortlist(self, current, k=3, per_parent=2, penalty=0.25):
        distances, predecessors = self.shortest_paths(current)
        leaves = [node for node in self.nodes.values()
                  if not node.children and not node.visits and node.id in distances]
        max_distance = max((distances[leaf.id] for leaf in leaves), default=0.0)

        def score(node):
            path = self.path(node)
            weights = [max(1, item.visits) for item in path]
            value = sum(item.quality * weight for item, weight in zip(path, weights)) / sum(weights)
            distance = distances[node.id] / max_distance if max_distance else 0.0
            return value - penalty * distance

        selected, used = [], Counter()
        ranked = sorted(((score(leaf), leaf) for leaf in leaves), key=lambda item: item[0], reverse=True)
        for value, leaf in ranked:
            if used[leaf.parent] < per_parent:
                route = []
                key = leaf.id
                while key != current.id:
                    route.append(self.nodes[key])
                    key = predecessors[key]
                selected.append((leaf, value, list(reversed(route))))
                used[leaf.parent] += 1
                if len(selected) == k:
                    break
        return selected

    def shortest_paths(self, current):
        distances = {current.id: 0.0}
        predecessors = {}
        queue = [(0.0, current.id)]
        while queue:
            cost, key = heappop(queue)
            if cost > distances[key]:
                continue
            for neighbor, edge in sorted(self.graph[key].items()):
                next_cost = cost + edge
                if next_cost < distances.get(neighbor, inf):
                    distances[neighbor] = next_cost
                    predecessors[neighbor] = key
                    heappush(queue, (next_cost, neighbor))
        return distances, predecessors
