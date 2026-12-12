"""Central game configuration (speeds, colours, sizes)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

Color = Tuple[int, int, int]

# ---- rendering -------------------------------------------------------------
MAX_TILE = 32
MIN_TILE = 14
HUD_HEIGHT = 76
MIN_WINDOW_WIDTH = 600
MAX_WINDOW_SIZE = (1100, 760)
FPS = 60

# ---- palette ---------------------------------------------------------------
BG: Color = (20, 16, 43)
WALL_FILL: Color = (35, 26, 92)
WALL_EDGE: Color = (91, 75, 214)
PELLET: Color = (255, 210, 122)
PLAYER: Color = (125, 255, 196)
INK: Color = (243, 239, 255)
MUTED: Color = (160, 150, 200)
FRIGHTENED: Color = (60, 90, 255)
GHOST_COLORS = {
    "Hunter": (255, 107, 74),
    "Ambusher": (255, 120, 220),
    "Learner": (90, 210, 255),
    "Chaser": (255, 190, 70),
}


@dataclass
class EngineConfig:
    """Tunable gameplay parameters (speeds are in tiles per second)."""

    player_speed: float = 5.0
    ghost_speed: float = 4.3
    lives: int = 3
    pellet_score: int = 10
    respawn_delay: float = 1.2
    ghost_release_interval: float = 2.5
    catch_radius: float = 0.6
    prediction_lookahead: int = 4
    prediction_window: int = 10
    default_algorithm: str = "A*"
    max_dt: float = 0.04
    power_score: int = 50
    ghost_score: int = 200
    power_duration: float = 7.0
    frightened_speed: float = 3.0
    eaten_delay: float = 3.0
