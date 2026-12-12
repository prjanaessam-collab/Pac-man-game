"""Depth-first search: complete on finite graphs but NOT optimal."""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Set, Tuple

from maze import Maze, Position
from search_utils import SearchResult, build_result, no_path, precheck, reconstruct_path


def dfs(maze: Maze, start: Position, goal: Position) -> SearchResult:
    started = time.perf_counter()
    early = precheck(maze, start, goal, started)
    if early is not None:
        return early

    stack: List[Tuple[Position, Optional[Position]]] = [(start, None)]
    visited: Set[Position] = set()
    came_from: Dict[Position, Optional[Position]] = {}
    expanded = 0

    while stack:
        node, parent = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        came_from[node] = parent
        expanded += 1
        if node == goal:
            path = reconstruct_path(came_from, goal)
            return build_result(path, len(path) - 1, expanded, started)
        # reversed so the first neighbour (UP) is explored first
        for nb in reversed(maze.neighbors(node)):
            if nb not in visited:
                stack.append((nb, node))
    return no_path(expanded, started)
