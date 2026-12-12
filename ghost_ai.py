"""Ghost decision makers.

* :class:`SearchController` - picks a target cell and follows the first step
  of the path returned by the currently selected search algorithm.
* :class:`QController` - uses a trained Q-table, falling back to search for
  states it has never seen.
"""
from __future__ import annotations

from typing import Callable, Optional

from algorithms import ALGORITHMS
from entities import Ghost, World
from maze import Direction, Position
from qlearning import QLearningAgent

TargetFn = Callable[[Ghost, World], Position]


def direct_target(_ghost: Ghost, world: World) -> Position:
    """Chase the player's current tile."""
    return world.player.nearest_tile


def predictive_target(ghost: Ghost, world: World) -> Position:
    """Chase where the probability model expects the player to be."""
    anchor = world.player.next_tile
    predicted = world.predictor.predict_position(world.maze, anchor, world.lookahead)
    return predicted if predicted != ghost.tile else world.player.nearest_tile


class SearchController:
    def __init__(self, target_fn: TargetFn) -> None:
        self.target_fn = target_fn

    def choose(self, ghost: Ghost, world: World) -> Optional[Direction]:
        # DFS gives a very different path from every cell, so replanning on each
        # tile makes the ghost ping-pong. Commit to a DFS plan until it ends.
        if world.algorithm == "DFS" and ghost.planned_by == "DFS" and ghost.tile in ghost.path:
            ghost.path = ghost.path[ghost.path.index(ghost.tile):]
            if len(ghost.path) >= 2:
                return Direction.between(ghost.path[0], ghost.path[1])
        ghost.planned_by = world.algorithm
        target = self.target_fn(ghost, world)
        result = ALGORITHMS[world.algorithm](world.maze, ghost.tile, target)
        ghost.target, ghost.last_result, ghost.path = target, result, result.path
        if len(result.path) < 2:
            return None
        return Direction.between(result.path[0], result.path[1])


class QController:
    def __init__(self, agent: QLearningAgent) -> None:
        self.agent = agent
        self._fallback = SearchController(direct_target)

    def choose(self, ghost: Ghost, world: World) -> Optional[Direction]:
        target = world.player.nearest_tile
        state = self.agent.encode_state(world.maze, ghost.tile, target)
        action = self.agent.best_action(state)
        if action is None:
            return self._fallback.choose(ghost, world)
        ghost.target, ghost.last_result, ghost.path = target, None, [ghost.tile, action.step(ghost.tile)]
        return action
