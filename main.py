"""Entry point: ``python main.py [--map classic|arena|generated] ...``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from algorithms import ALGORITHMS
from config import FPS, EngineConfig
from engine import GameEngine, GameStatus
from maps import MAP_NAMES, load_maze
from maze import Direction
from qlearning import QLearningAgent

Q_TABLE = Path(__file__).with_name("q_table.json")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Maze Muncher - pathfinding & probability AI demo")
    p.add_argument("--map", choices=MAP_NAMES, default="classic")
    p.add_argument("--seed", type=int, default=0, help="seed for the generated map")
    p.add_argument("--rows", type=int, default=21)
    p.add_argument("--cols", type=int, default=31)
    p.add_argument("--algorithm", choices=list(ALGORITHMS), default="A*")
    p.add_argument("--lives", type=int, default=3)
    p.add_argument("--no-qlearning", action="store_true", help="do not load q_table.json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import pygame  # imported lazily so the logic/tests work without pygame

    from renderer import Renderer

    maze = load_maze(args.map, seed=args.seed, rows=args.rows, cols=args.cols)
    agent = None
    if not args.no_qlearning and Q_TABLE.exists():
        agent = QLearningAgent.load(str(Q_TABLE))
    engine = GameEngine(maze, EngineConfig(lives=args.lives, default_algorithm=args.algorithm), q_agent=agent)

    pygame.init()
    renderer = Renderer(engine)
    clock = pygame.time.Clock()

    moves = {
        pygame.K_UP: Direction.UP, pygame.K_w: Direction.UP,
        pygame.K_DOWN: Direction.DOWN, pygame.K_s: Direction.DOWN,
        pygame.K_LEFT: Direction.LEFT, pygame.K_a: Direction.LEFT,
        pygame.K_RIGHT: Direction.RIGHT, pygame.K_d: Direction.RIGHT,
    }
    algo_keys = {pygame.K_1 + i: name for i, name in enumerate(ALGORITHMS)}

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in moves:
                    engine.set_direction(moves[event.key])
                elif event.key in algo_keys:
                    engine.set_algorithm(algo_keys[event.key])
                elif event.key == pygame.K_h:
                    renderer.show_paths = not renderer.show_paths
                elif event.key == pygame.K_p:
                    engine.toggle_pause()
                elif event.key == pygame.K_r or (
                    event.key in (pygame.K_RETURN, pygame.K_SPACE) and engine.status is not GameStatus.PLAYING
                ):
                    engine.restart()
        engine.update(dt)
        renderer.draw(pygame.time.get_ticks() / 1000.0)

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
