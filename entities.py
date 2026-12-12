"""Game actors: tile-based movers with smooth interpolation.

An actor always travels between tile centres. ``(row, col)`` is the tile it
last arrived at, ``direction`` the way it is heading and ``progress`` (0..1)
how far it is toward the next tile. Decisions are only taken at tile centres,
which keeps movement wall-safe by construction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional, Protocol, Tuple

from maze import Direction, Maze, Position
from predictor import MovementPredictor
from search_utils import SearchResult, distance_map

Chooser = Callable[["Actor"], Optional[Direction]]


class Actor:
    def __init__(self, start: Position, speed: float) -> None:
        self.home = start
        self.speed = speed
        self.row, self.col = start
        self.direction: Optional[Direction] = None
        self.progress = 0.0

    # --------------------------------------------------------------- geometry
    @property
    def tile(self) -> Position:
        return self.row, self.col

    @property
    def visual_pos(self) -> Tuple[float, float]:
        if self.direction is None:
            return float(self.row), float(self.col)
        return (
            self.row + self.direction.dr * self.progress,
            self.col + self.direction.dc * self.progress,
        )

    @property
    def nearest_tile(self) -> Position:
        r, c = self.visual_pos
        return math.floor(r + 0.5), math.floor(c + 0.5)

    @property
    def next_tile(self) -> Position:
        """Tile the actor is heading to (its own tile when standing still)."""
        if self.direction is None or self.progress == 0.0:
            return self.tile
        return self.direction.step(self.tile)

    # --------------------------------------------------------------- movement
    def reset(self) -> None:
        self.row, self.col = self.home
        self.direction = None
        self.progress = 0.0

    def reverse(self) -> None:
        """Turn around in the middle of a corridor without teleporting."""
        if self.direction is None:
            return
        self.row += self.direction.dr
        self.col += self.direction.dc
        self.progress = 1.0 - self.progress
        self.direction = self.direction.opposite

    def advance(self, dt: float, choose: Chooser) -> None:
        distance = self.speed * dt
        while distance > 1e-9:
            if self.progress == 0.0:
                self.direction = choose(self)
                if self.direction is None:
                    return
            step = min(distance, 1.0 - self.progress)
            self.progress += step
            distance -= step
            if self.progress >= 1.0 - 1e-9:
                self.row += self.direction.dr
                self.col += self.direction.dc
                self.progress = 0.0


class Player(Actor):
    """Keyboard-controlled actor with 'buffered' turns."""

    def __init__(self, start: Position, speed: float) -> None:
        super().__init__(start, speed)
        self.desired: Optional[Direction] = None
        self.facing = Direction.LEFT
        self.on_turn: Optional[Callable[[Position, Direction], None]] = None

    def reset(self) -> None:
        super().reset()
        self.desired = None

    def request(self, direction: Direction) -> None:
        self.desired = direction
        if self.direction is not None and self.progress > 0 and direction == self.direction.opposite:
            self.reverse()

    def update(self, dt: float, maze: Maze) -> None:
        self.advance(dt, lambda _actor: self._choose(maze))

    def _choose(self, maze: Maze) -> Optional[Direction]:
        pos = self.tile
        for candidate in (self.desired, self.direction):
            if candidate is not None and maze.is_walkable(candidate.step(pos)):
                self.facing = candidate
                if self.on_turn is not None:
                    self.on_turn(pos, candidate)
                return candidate
        return None


@dataclass
class World:
    """Read-only view of the game handed to ghost controllers."""

    maze: Maze
    player: Player
    predictor: MovementPredictor
    algorithm: str = "A*"
    lookahead: int = 4


class Controller(Protocol):
    def choose(self, ghost: "Ghost", world: World) -> Optional[Direction]: ...


class Ghost(Actor):
    def __init__(self, start: Position, name: str, speed: float, controller: Controller, release_delay: float) -> None:
        super().__init__(start, speed)
        self.name = name
        self.controller = controller
        self.release_delay = release_delay
        self._timer = release_delay
        self.last_result: Optional[SearchResult] = None
        self.target: Optional[Position] = None
        self.path: List[Position] = []
        self.normal_speed = speed
        self.frightened_time = 0.0
        self.eaten = False  # waiting at home after being eaten
        self.planned_by = ""

    @property
    def frightened(self) -> bool:
        return self.frightened_time > 0

    def frighten(self, duration: float, speed: float) -> None:
        if self.eaten:
            return
        self.frightened_time = duration
        self.speed = speed
        self.last_result, self.target, self.path = None, None, []
        if self.progress > 0:
            self.reverse()

    def send_home(self, delay: float) -> None:
        self.reset()
        self._timer = delay
        self.eaten = True

    def _flee(self, world: World) -> Optional[Direction]:
        """Step to the neighbour farthest (true maze distance) from the player."""
        dist = distance_map(world.maze, world.player.nearest_tile)
        options = world.maze.valid_directions(self.tile)
        return max(options, key=lambda d: dist.get(d.step(self.tile), 0), default=None)

    def reset(self) -> None:
        super().reset()
        self._timer = self.release_delay
        self.speed = self.normal_speed
        self.frightened_time = 0.0
        self.eaten = False
        self.last_result = None
        self.target = None
        self.path = []

    @property
    def released(self) -> bool:
        return self._timer <= 0

    def update(self, dt: float, world: World) -> None:
        if self.frightened_time > 0:
            self.frightened_time -= dt
            if self.frightened_time <= 0:
                self.speed = self.normal_speed
        if self._timer > 0:
            self._timer -= dt
            return
        self.eaten = False
        self.advance(dt, lambda _actor: self._flee(world) if self.frightened else self.controller.choose(self, world))
