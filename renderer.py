"""pygame rendering. Contains no game rules - it only draws an engine's state."""
from __future__ import annotations

import math
from typing import Tuple

import pygame

import config as cfg
from engine import GameEngine, GameStatus
from maze import Maze


def compute_tile_size(maze: Maze) -> int:
    max_w, max_h = cfg.MAX_WINDOW_SIZE
    tile = min(cfg.MAX_TILE, max_w // maze.cols, (max_h - cfg.HUD_HEIGHT) // maze.rows)
    return max(cfg.MIN_TILE, tile)


class Renderer:
    def __init__(self, engine: GameEngine) -> None:
        self.engine = engine
        maze = engine.maze
        self.tile = compute_tile_size(maze)
        self.board_w = maze.cols * self.tile
        self.board_h = maze.rows * self.tile
        self.width = max(self.board_w, cfg.MIN_WINDOW_WIDTH)
        self.height = self.board_h + cfg.HUD_HEIGHT
        self.offset_x = (self.width - self.board_w) // 2
        self.offset_y = cfg.HUD_HEIGHT
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Maze Muncher - AI Edition")
        self.font = pygame.font.Font(None, 24)
        self.small = pygame.font.Font(None, 20)
        self.big = pygame.font.Font(None, 56)
        self.show_paths = False
        self._walls = self._render_walls()

    # ------------------------------------------------------------------ helpers
    def _center(self, row: float, col: float) -> Tuple[int, int]:
        t = self.tile
        return (
            int(self.offset_x + (col + 0.5) * t),
            int(self.offset_y + (row + 0.5) * t),
        )

    def _render_walls(self) -> pygame.Surface:
        surface = pygame.Surface((self.width, self.height))
        surface.fill(cfg.BG)
        t, maze = self.tile, self.engine.maze
        for r in range(maze.rows):
            for c in range(maze.cols):
                if maze.grid[r][c] == 1:
                    rect = pygame.Rect(self.offset_x + c * t + 1, self.offset_y + r * t + 1, t - 2, t - 2)
                    pygame.draw.rect(surface, cfg.WALL_FILL, rect, border_radius=t // 3)
                    pygame.draw.rect(surface, cfg.WALL_EDGE, rect, 2, border_radius=t // 3)
        return surface

    # ---------------------------------------------------------------- main draw
    def draw(self, now: float) -> None:
        e = self.engine
        self.screen.blit(self._walls, (0, 0))
        self._draw_pellets(now)
        if self.show_paths:
            self._draw_paths()
        self._draw_player(now)
        for ghost in e.ghosts:
            self._draw_ghost(ghost, now)
        self._draw_hud()
        if e.paused:
            self._overlay("PAUSED", "Press P to resume")
        elif e.status is GameStatus.WON:
            self._overlay("YOU WIN!", f"Score {e.score}  -  press R or ENTER to play again")
        elif e.status is GameStatus.LOST:
            self._overlay("GAME OVER", f"Score {e.score}  -  press R or ENTER to play again")
        pygame.display.flip()

    def _draw_pellets(self, now: float) -> None:
        radius = max(2, self.tile // 9)
        for r, c in self.engine.maze.pellets:
            size = radius * 3 if (r, c) in self.engine.maze.power_pellets else radius
            pygame.draw.circle(self.screen, cfg.PELLET, self._center(r, c), size)

    def _draw_paths(self) -> None:
        for ghost in self.engine.ghosts:
            if len(ghost.path) >= 2:
                color = cfg.GHOST_COLORS.get(ghost.name, cfg.MUTED)
                points = [self._center(r, c) for r, c in ghost.path]
                pygame.draw.lines(self.screen, color, False, points, 2)
            if ghost.target is not None:
                color = cfg.GHOST_COLORS.get(ghost.name, cfg.MUTED)
                pygame.draw.circle(self.screen, color, self._center(*ghost.target), self.tile // 4, 2)

    def _draw_player(self, now: float) -> None:
        p = self.engine.player
        cx, cy = self._center(*p.visual_pos)
        pulse = 1 + 0.06 * math.sin(now * 16)
        pygame.draw.circle(self.screen, cfg.PLAYER, (cx, cy), int(self.tile * 0.42 * pulse))
        fx, fy = p.facing.dc, p.facing.dr
        t = self.tile
        pygame.draw.circle(self.screen, (255, 255, 255), (int(cx + fx * t * 0.12), int(cy + fy * t * 0.12 - t * 0.05)), max(2, int(t * 0.14)))
        pygame.draw.circle(self.screen, (13, 42, 31), (int(cx + fx * t * 0.18), int(cy + fy * t * 0.18 - t * 0.05)), max(1, int(t * 0.07)))

    def _draw_ghost(self, ghost, now: float) -> None:
        cx, cy = self._center(*ghost.visual_pos)
        t = self.tile
        color = cfg.GHOST_COLORS.get(ghost.name, cfg.MUTED)
        if ghost.frightened:
            # blink white during the last two seconds
            blink = ghost.frightened_time < 2 and int(now * 8) % 2
            color = cfg.INK if blink else cfg.FRIGHTENED
        points = []
        for i in range(16):
            angle = i * math.pi / 8 + now * 1.5
            radius = t * (0.3 if i % 2 else 0.46)
            points.append((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius))
        pygame.draw.polygon(self.screen, color, points)
        for side in (-1, 1):
            pygame.draw.circle(self.screen, (255, 255, 255), (int(cx + side * t * 0.12), int(cy - t * 0.04)), max(2, int(t * 0.08)))

    def _draw_hud(self) -> None:
        e = self.engine
        pygame.draw.rect(self.screen, cfg.BG, (0, 0, self.width, cfg.HUD_HEIGHT))
        line1 = f"Score {e.score}    Lives {e.lives}    Pellets left {e.maze.pellets_left}"
        line2 = (
            f"Algorithm [1-5]: {e.algorithm}    Prediction accuracy: {e.predictor.accuracy:.0%}"
            f"    H: paths {'ON' if self.show_paths else 'off'}    P: pause"
        )
        self.screen.blit(self.font.render(line1, True, cfg.INK), (12, 6))
        self.screen.blit(self.small.render(line2, True, cfg.MUTED), (12, 30))
        x = 12
        for ghost in e.ghosts:
            r = ghost.last_result
            info = f"{ghost.name}: {r.nodes_expanded} nodes, {r.time_ms:.2f} ms" if r else f"{ghost.name}: -"
            surf = self.small.render(info, True, cfg.GHOST_COLORS.get(ghost.name, cfg.MUTED))
            self.screen.blit(surf, (x, 52))
            x += surf.get_width() + 18

    def _overlay(self, title: str, subtitle: str) -> None:
        veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        veil.fill((20, 16, 43, 215))
        self.screen.blit(veil, (0, 0))
        t1 = self.big.render(title, True, cfg.PLAYER)
        t2 = self.font.render(subtitle, True, cfg.INK)
        self.screen.blit(t1, t1.get_rect(center=(self.width // 2, self.height // 2 - 20)))
        self.screen.blit(t2, t2.get_rect(center=(self.width // 2, self.height // 2 + 30)))
