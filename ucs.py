"""Uniform-cost search (Dijkstra). Optimal for any non-negative step cost."""
from __future__ import annotations

import heapq
import itertools
import math
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from maze import Maze, Position
from search_utils import SearchResult, build_result, no_path, precheck, reconstruct_path

StepCost = Callable[[Position, Position], float]


def _unit_cost(_a: Position, _b: Position) -> float:
    return 1.0


def ucs(maze: Maze, start: Position, goal: Position, step_cost: StepCost = _unit_cost) -> SearchResult:
    started = time.perf_counter()
    early = precheck(maze, start, goal, started)
    if early is not None:
        return early

    tie = itertools.count()
    frontier: List[Tuple[float, int, Position]] = [(0.0, next(tie), start)]
    best: Dict[Position, float] = {start: 0.0}
    came_from: Dict[Position, Optional[Position]] = {start: None}
    closed: Set[Position] = set()
    expanded = 0

    while frontier:
        cost, _, node = heapq.heappop(frontier)
        if node in closed:
            continue
        closed.add(node)
        expanded += 1
        if node == goal:
            return build_result(reconstruct_path(came_from, goal), cost, expanded, started)
        for nb in maze.neighbors(node):
            if nb in closed:
                continue
            new_cost = cost + step_cost(node, nb)
            if new_cost < best.get(nb, math.inf):
                best[nb] = new_cost
                came_from[nb] = node
                heapq.heappush(frontier, (new_cost, next(tie), nb))
    return no_path(expanded, started)
