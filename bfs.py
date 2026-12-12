"""Breadth-first search: optimal for unit-cost grids, expands in rings."""
from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, Optional

from maze import Maze, Position
from search_utils import SearchResult, build_result, no_path, precheck, reconstruct_path


def bfs(maze: Maze, start: Position, goal: Position) -> SearchResult:
    started = time.perf_counter()
    early = precheck(maze, start, goal, started)
    if early is not None:
        return early

    queue: Deque[Position] = deque([start])
    came_from: Dict[Position, Optional[Position]] = {start: None}
    expanded = 0

    while queue:
        node = queue.popleft()
        expanded += 1
        if node == goal:
            path = reconstruct_path(came_from, goal)
            return build_result(path, len(path) - 1, expanded, started)
        for nb in maze.neighbors(node):
            if nb not in came_from:  # marked when discovered -> no duplicates in queue
                came_from[nb] = node
                queue.append(nb)
    return no_path(expanded, started)
