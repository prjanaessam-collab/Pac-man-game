"""Registry of search algorithms (insertion order = keyboard order 1..5)."""
from __future__ import annotations

from typing import Callable, Dict, Tuple

from astar import astar
from bfs import bfs
from dfs import dfs
from greedy import greedy
from maze import Maze, Position
from search_utils import SearchResult
from ucs import ucs

SearchFn = Callable[[Maze, Position, Position], SearchResult]

ALGORITHMS: Dict[str, SearchFn] = {
    "A*": astar,
    "BFS": bfs,
    "DFS": dfs,
    "UCS": ucs,
    "Greedy": greedy,
}
OPTIMAL: Tuple[str, ...] = ("A*", "BFS", "UCS")
