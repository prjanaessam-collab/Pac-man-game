"""Shared helpers for every search algorithm.

All algorithms return a :class:`SearchResult` and follow the same contract::

    algorithm(maze, start, goal) -> SearchResult

``nodes_expanded`` counts nodes *removed from the frontier and processed*
(goal test is performed at removal time for every algorithm), which keeps the
numbers directly comparable between algorithms.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Callable, Deque, Dict, List, NamedTuple, Optional

from maze import Maze, Position

Heuristic = Callable[[Position, Position], float]


class SearchResult(NamedTuple):
    """Outcome of one search (tuple-unpackable)."""

    path: List[Position]  # start ... goal, empty when no path exists
    cost: float  # path cost, ``math.inf`` when unreachable
    nodes_expanded: int
    time_ms: float

    @property
    def found(self) -> bool:
        return bool(self.path)


def manhattan(a: Position, b: Position) -> int:
    """Admissible and consistent heuristic for 4-connected grids."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct_path(came_from: Dict[Position, Optional[Position]], goal: Position) -> List[Position]:
    path: List[Position] = []
    node: Optional[Position] = goal
    while node is not None:
        path.append(node)
        node = came_from[node]
    path.reverse()
    return path


def build_result(path: List[Position], cost: float, expanded: int, started: float) -> SearchResult:
    return SearchResult(path, cost, expanded, (time.perf_counter() - started) * 1000.0)


def no_path(expanded: int, started: float) -> SearchResult:
    return build_result([], math.inf, expanded, started)


def precheck(maze: Maze, start: Position, goal: Position, started: float) -> Optional[SearchResult]:
    """Handle invalid endpoints and the ``start == goal`` case."""
    if not (maze.is_walkable(start) and maze.is_walkable(goal)):
        return no_path(0, started)
    if start == goal:
        return build_result([start], 0, 0, started)
    return None


def validate_path(maze: Maze, path: List[Position], start: Position, goal: Position) -> bool:
    """True iff ``path`` is a contiguous walk of walkable cells from start to goal."""
    if not path or path[0] != start or path[-1] != goal:
        return False
    if not all(maze.is_walkable(p) for p in path):
        return False
    return all(manhattan(a, b) == 1 for a, b in zip(path, path[1:]))


def distance_map(maze: Maze, source: Position) -> Dict[Position, int]:
    """Exact shortest distance from ``source`` to every reachable cell (BFS flood)."""
    if not maze.is_walkable(source):
        return {}
    dist = {source: 0}
    queue: Deque[Position] = deque([source])
    while queue:
        node = queue.popleft()
        for nb in maze.neighbors(node):
            if nb not in dist:
                dist[nb] = dist[node] + 1
                queue.append(nb)
    return dist
