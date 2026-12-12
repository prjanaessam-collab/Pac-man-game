"""Built-in maps plus a seeded procedural maze generator."""
from __future__ import annotations

import random
from typing import Dict, List

from maze import Maze

CLASSIC: List[str] = [
    "#################",
    "#o......#......o#",
    "#.##.##.#.##.##.#",
    "#...............#",
    "#.##.#.###.#.##.#",
    "#....#.....#....#",
    "####.### ###.####",
    "#...  #GGG#  ...#",
    "####.#######.####",
    "#.##.#.....#.##.#",
    "#.##.#.###.#.##.#",
    "#.......#.......#",
    "#.##.#######.##.#",
    "#o......P......o#",
    "#################",
]

ARENA: List[str] = [
    "#####################",
    "#o.................o#",
    "#.##.####...####.##.#",
    "#...................#",
    "#.#######.#.#######.#",
    "#G.................G#",
    "#.#######.#.#######.#",
    "#...................#",
    "#.##.####...####.##.#",
    "#o........P........o#",
    "#####################",
]

STATIC_MAPS: Dict[str, List[str]] = {"classic": CLASSIC, "arena": ARENA}
MAP_NAMES = tuple(STATIC_MAPS) + ("generated",)


def generate_layout(
    rows: int = 21,
    cols: int = 31,
    seed: int = 0,
    loop_prob: float = 0.08,
    ghosts: int = 3,
) -> List[str]:
    """Carve a random maze (iterative DFS) and optionally add loops.

    ``rows`` and ``cols`` must be odd. ``loop_prob`` is the chance of knocking
    down each wall segment that separates two corridors; ``0`` yields a
    *perfect* maze (exactly one path between any two cells).
    """
    if rows % 2 == 0 or cols % 2 == 0 or rows < 5 or cols < 5:
        raise ValueError("rows and cols must be odd numbers >= 5")
    if not 1 <= ghosts <= 4:
        raise ValueError("ghosts must be between 1 and 4")
    rng = random.Random(seed)
    grid = [["#"] * cols for _ in range(rows)]
    grid[1][1] = " "
    stack = [(1, 1)]
    while stack:
        r, c = stack[-1]
        options = []
        for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            nr, nc = r + dr, c + dc
            if 0 < nr < rows - 1 and 0 < nc < cols - 1 and grid[nr][nc] == "#":
                options.append((nr, nc, dr, dc))
        if options:
            nr, nc, dr, dc = rng.choice(options)
            grid[r + dr // 2][c + dc // 2] = " "
            grid[nr][nc] = " "
            stack.append((nr, nc))
        else:
            stack.pop()

    if loop_prob > 0:
        for r in range(1, rows - 1):
            for c in range(1, cols - 1):
                if grid[r][c] != "#":
                    continue
                horizontal = grid[r][c - 1] == " " and grid[r][c + 1] == " "
                vertical = grid[r - 1][c] == " " and grid[r + 1][c] == " "
                if (horizontal or vertical) and rng.random() < loop_prob:
                    grid[r][c] = " "

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == " ":
                grid[r][c] = "."
    grid[rows - 2][1] = "P"
    spawns = [(1, cols - 2), (rows - 2, cols - 2), (1, 1), (rows // 2 | 1, cols // 2 | 1)]
    for r, c in spawns[:ghosts]:
        grid[r][c] = "G"
    # power pellets: the free pellet cell closest to each corner
    for cr, cc in ((1, 1), (1, cols - 2), (rows - 2, 1), (rows - 2, cols - 2)):
        free = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "."]
        if free:
            r, c = min(free, key=lambda p: abs(p[0] - cr) + abs(p[1] - cc))
            grid[r][c] = "o"
    return ["".join(row) for row in grid]


def load_maze(name: str = "classic", seed: int = 0, rows: int = 21, cols: int = 31) -> Maze:
    """Build and validate a maze by name (``classic``, ``arena``, ``generated``)."""
    if name == "generated":
        maze = Maze(generate_layout(rows, cols, seed), name=f"generated(seed={seed})")
    elif name in STATIC_MAPS:
        maze = Maze(STATIC_MAPS[name], name=name)
    else:
        raise ValueError(f"unknown map {name!r}; choose from {', '.join(MAP_NAMES)}")
    maze.validate()
    return maze
