"""Greedy best-first search: follows the heuristic only. Fast, NOT optimal."""
from __future__ import annotations

import heapq
import itertools
import time
from typing import Dict, List, Optional, Set, Tuple

from maze import Maze, Position
from search_utils import (
    Heuristic,
    SearchResult,
    build_result,
    manhattan,
    no_path,
    precheck,
    reconstruct_path,
)


def greedy(maze: Maze, start: Position, goal: Position, heuristic: Heuristic = manhattan) -> SearchResult:
    started = time.perf_counter()
    early = precheck(maze, start, goal, started)
    if early is not None:
        return early

    tie = itertools.count()
    frontier: List[Tuple[float, int, Position, Optional[Position]]] = [
        (heuristic(start, goal), next(tie), start, None)
    ]
    visited: Set[Position] = set()
    came_from: Dict[Position, Optional[Position]] = {}
    expanded = 0

    while frontier:
        _, _, node, parent = heapq.heappop(frontier)
        if node in visited:
            continue
        visited.add(node)
        came_from[node] = parent
        expanded += 1
        if node == goal:
            path = reconstruct_path(came_from, goal)
            return build_result(path, len(path) - 1, expanded, started)
        for nb in maze.neighbors(node):
            if nb not in visited:
                heapq.heappush(frontier, (heuristic(nb, goal), next(tie), nb, node))
    return no_path(expanded, started)
