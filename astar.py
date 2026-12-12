"""A* search with a pluggable heuristic (Manhattan distance by default).

    f(n) = g(n) + h(n)

``g(n)`` is the exact cost from the start, ``h(n)`` the heuristic estimate to
the goal. The frontier is a binary heap ordered by ``f`` (ties: smaller ``h``,
then insertion order for determinism).
"""
from __future__ import annotations

import heapq
import itertools
import math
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


def astar(maze: Maze, start: Position, goal: Position, heuristic: Heuristic = manhattan) -> SearchResult:
    started = time.perf_counter()
    early = precheck(maze, start, goal, started)
    if early is not None:
        return early

    tie = itertools.count()
    h0 = heuristic(start, goal)
    frontier: List[Tuple[float, float, int, Position]] = [(h0, h0, next(tie), start)]
    g_cost: Dict[Position, int] = {start: 0}
    came_from: Dict[Position, Optional[Position]] = {start: None}
    closed: Set[Position] = set()
    expanded = 0

    while frontier:
        _, _, _, node = heapq.heappop(frontier)
        if node in closed:
            continue  # stale heap entry
        closed.add(node)
        expanded += 1
        if node == goal:
            return build_result(reconstruct_path(came_from, goal), g_cost[node], expanded, started)
        for nb in maze.neighbors(node):
            if nb in closed:
                continue
            new_g = g_cost[node] + 1
            if new_g < g_cost.get(nb, math.inf):
                g_cost[nb] = new_g
                came_from[nb] = node
                h = heuristic(nb, goal)
                heapq.heappush(frontier, (new_g + h, h, next(tie), nb))
    return no_path(expanded, started)
