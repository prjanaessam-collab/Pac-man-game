"""Maze model: grid matrix, walls, pellets, spawn points and basic queries.

Coordinates are always ``(row, col)``. The matrix uses ``1`` for walls and
``0`` for walkable cells, so every other module (search, AI, rendering) can
share the exact same representation.
"""
from __future__ import annotations

from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

Position = Tuple[int, int]

WALL = 1
PATH = 0

CHAR_WALL = "#"
CHAR_PELLET = "."
CHAR_POWER = "o"
CHAR_EMPTY = " "
CHAR_PLAYER = "P"
CHAR_GHOST = "G"


class MazeError(ValueError):
    """Raised when a layout is malformed or fails validation."""


class Direction(Enum):
    """The four grid directions. Declaration order is used for tie-breaking."""

    UP = (-1, 0)
    DOWN = (1, 0)
    LEFT = (0, -1)
    RIGHT = (0, 1)

    @property
    def dr(self) -> int:
        return self.value[0]

    @property
    def dc(self) -> int:
        return self.value[1]

    @property
    def opposite(self) -> "Direction":
        return _OPPOSITE[self]

    def step(self, pos: Position) -> Position:
        """Return the neighbouring cell of ``pos`` in this direction."""
        return pos[0] + self.dr, pos[1] + self.dc

    @classmethod
    def between(cls, a: Position, b: Position) -> Optional["Direction"]:
        """Direction of the single step ``a -> b`` (``None`` if not adjacent)."""
        return _BY_DELTA.get((b[0] - a[0], b[1] - a[1]))


_OPPOSITE: Dict[Direction, Direction] = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
}
_BY_DELTA: Dict[Tuple[int, int], Direction] = {d.value: d for d in Direction}


class Maze:
    """Grid maze built from an ASCII layout.

    Layout legend::

        #  wall            .  pellet
        (space) empty path P  player start
        G  ghost start
    """

    def __init__(self, layout: Sequence[str], name: str = "custom") -> None:
        rows = list(layout)
        if not rows:
            raise MazeError("layout is empty")
        width = len(rows[0])
        if width == 0 or any(len(r) != width for r in rows):
            raise MazeError("all layout rows must have the same non-zero length")

        grid: List[List[int]] = []
        pellets: Set[Position] = set()
        ghosts: List[Position] = []
        power: Set[Position] = set()
        player: Optional[Position] = None

        for r, line in enumerate(rows):
            row: List[int] = []
            for c, ch in enumerate(line):
                if ch == CHAR_WALL:
                    row.append(WALL)
                    continue
                row.append(PATH)
                if ch == CHAR_PELLET:
                    pellets.add((r, c))
                elif ch == CHAR_POWER:
                    pellets.add((r, c))
                    power.add((r, c))
                elif ch == CHAR_PLAYER:
                    if player is not None:
                        raise MazeError("more than one player start")
                    player = (r, c)
                elif ch == CHAR_GHOST:
                    ghosts.append((r, c))
                elif ch != CHAR_EMPTY:
                    raise MazeError(f"unknown layout character {ch!r} at {(r, c)}")
            grid.append(row)

        if player is None:
            raise MazeError("layout has no player start 'P'")

        self.name = name
        self.grid = grid
        self.rows = len(grid)
        self.cols = width
        self.player_start: Position = player
        self.ghost_starts: List[Position] = ghosts
        self._initial_pellets = frozenset(pellets)
        self.pellets: Set[Position] = set(pellets)
        self._initial_power = frozenset(power)
        self.power_pellets: Set[Position] = set(power)

    # ------------------------------------------------------------------ queries
    def in_bounds(self, pos: Position) -> bool:
        return 0 <= pos[0] < self.rows and 0 <= pos[1] < self.cols

    def is_walkable(self, pos: Position) -> bool:
        return self.in_bounds(pos) and self.grid[pos[0]][pos[1]] == PATH

    def valid_directions(self, pos: Position) -> List[Direction]:
        return [d for d in Direction if self.is_walkable(d.step(pos))]

    def neighbors(self, pos: Position) -> List[Position]:
        return [d.step(pos) for d in Direction if self.is_walkable(d.step(pos))]

    def walkable_cells(self) -> List[Position]:
        return [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] == PATH
        ]

    def reachable_from(self, start: Position) -> Set[Position]:
        """Flood fill of every cell reachable from ``start``."""
        if not self.is_walkable(start):
            return set()
        seen = {start}
        stack = [start]
        while stack:
            for nb in self.neighbors(stack.pop()):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return seen

    # ------------------------------------------------------------------ pellets
    @property
    def pellets_left(self) -> int:
        return len(self.pellets)

    @property
    def total_pellets(self) -> int:
        return len(self._initial_pellets)

    def eat(self, pos: Position) -> bool:
        """Remove the pellet at ``pos``; return True if there was one."""
        if pos in self.pellets:
            self.pellets.remove(pos)
            return True
        return False

    def eat_power(self, pos: Position) -> bool:
        """True if ``pos`` held a power pellet (call together with ``eat``)."""
        if pos in self.power_pellets:
            self.power_pellets.remove(pos)
            return True
        return False

    def reset(self) -> None:
        self.power_pellets = set(self._initial_power)
        self.pellets = set(self._initial_pellets)

    # --------------------------------------------------------------- validation
    def validate(self) -> None:
        """Raise :class:`MazeError` unless the maze is playable."""
        reachable = self.reachable_from(self.player_start)
        orphans = [p for p in self._initial_pellets if p not in reachable]
        if orphans:
            raise MazeError(f"{len(orphans)} pellet(s) unreachable from player start")
        for g in self.ghost_starts:
            if g not in reachable:
                raise MazeError(f"ghost start {g} is not connected to the player")
        if not self.ghost_starts:
            raise MazeError("maze has no ghost start 'G'")
        if not self._initial_pellets:
            raise MazeError("maze has no pellets")

    def __repr__(self) -> str:
        return f"Maze({self.name!r}, {self.rows}x{self.cols}, pellets={self.total_pellets})"
