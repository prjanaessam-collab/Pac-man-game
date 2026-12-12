"""Pure game logic (no pygame): rules, scoring, collisions, win/lose, restart."""
from __future__ import annotations

import math
from enum import Enum
from typing import List, Optional

from algorithms import ALGORITHMS
from config import EngineConfig
from entities import Ghost, Player, World
from ghost_ai import QController, SearchController, direct_target, predictive_target
from maze import Direction, Maze
from predictor import MovementPredictor
from qlearning import QLearningAgent


class GameStatus(Enum):
    PLAYING = "playing"
    WON = "won"
    LOST = "lost"


class GameEngine:
    def __init__(
        self,
        maze: Maze,
        config: Optional[EngineConfig] = None,
        q_agent: Optional[QLearningAgent] = None,
    ) -> None:
        self.maze = maze
        self.config = config or EngineConfig()
        self.q_agent = q_agent
        self.predictor = MovementPredictor(window=self.config.prediction_window)
        self.player = Player(maze.player_start, self.config.player_speed)
        self.player.on_turn = self._on_player_turn
        self.ghosts: List[Ghost] = self._build_ghosts()
        self.world = World(
            maze=maze,
            player=self.player,
            predictor=self.predictor,
            algorithm=self.config.default_algorithm,
            lookahead=self.config.prediction_lookahead,
        )
        self.paused = False
        self.restart()

    # ------------------------------------------------------------------ setup
    def _build_ghosts(self) -> List[Ghost]:
        cfg = self.config
        roster = [
            ("Hunter", SearchController(direct_target)),
            ("Ambusher", SearchController(predictive_target)),
            ("Learner", QController(self.q_agent)) if self.q_agent else ("Chaser", SearchController(direct_target)),
            ("Hunter", SearchController(direct_target)),
        ]
        ghosts = []
        for i, start in enumerate(self.maze.ghost_starts):
            name, controller = roster[i % len(roster)]
            ghosts.append(Ghost(start, name, cfg.ghost_speed, controller, i * cfg.ghost_release_interval))
        return ghosts

    def restart(self) -> None:
        self.maze.reset()
        self.player.reset()
        for g in self.ghosts:
            g.reset()
        self.predictor.reset()
        self.score = 0
        self.lives = self.config.lives
        self.status = GameStatus.PLAYING
        self.freeze = 0.0
        self.elapsed = 0.0
        self.paused = False

    # ---------------------------------------------------------------- controls
    def set_direction(self, direction: Direction) -> None:
        if self.status is GameStatus.PLAYING and not self.paused:
            self.player.request(direction)

    def set_algorithm(self, name: str) -> None:
        if name not in ALGORITHMS:
            raise KeyError(f"unknown algorithm {name!r}")
        self.world.algorithm = name

    @property
    def algorithm(self) -> str:
        return self.world.algorithm

    def toggle_pause(self) -> None:
        if self.status is GameStatus.PLAYING:
            self.paused = not self.paused

    def _on_player_turn(self, position, direction) -> None:
        self.predictor.record(direction, self.maze, position)

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        if self.status is not GameStatus.PLAYING or self.paused:
            return
        dt = min(dt, self.config.max_dt)
        if self.freeze > 0:
            self.freeze -= dt
            return
        self.elapsed += dt

        self.player.update(dt, self.maze)
        tile = self.player.nearest_tile
        if self.maze.eat(tile):
            if self.maze.eat_power(tile):
                self.score += self.config.power_score
                for g in self.ghosts:
                    g.frighten(self.config.power_duration, self.config.frightened_speed)
            else:
                self.score += self.config.pellet_score
            if self.maze.pellets_left == 0:
                self.status = GameStatus.WON
                return

        for ghost in self.ghosts:
            ghost.update(dt, self.world)
        self._check_collisions()

    def _check_collisions(self) -> None:
        pr, pc = self.player.visual_pos
        for ghost in self.ghosts:
            if ghost.eaten:
                continue
            gr, gc = ghost.visual_pos
            if math.hypot(pr - gr, pc - gc) < self.config.catch_radius:
                if ghost.frightened:
                    self.score += self.config.ghost_score
                    ghost.send_home(self.config.eaten_delay)
                    continue
                self._lose_life()
                return

    def _lose_life(self) -> None:
        self.lives -= 1
        if self.lives <= 0:
            self.status = GameStatus.LOST
            return
        self.player.reset()
        for g in self.ghosts:
            g.reset()
        self.predictor.clear_history()
        self.freeze = self.config.respawn_delay
