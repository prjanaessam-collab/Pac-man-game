"""Probabilistic model of the player's next move.

The model blends two estimates over the *currently valid* directions only:

* **Recency-weighted frequency** of the last ``window`` moves
  (a move ``k`` steps ago has weight ``decay**k``).
* **First-order Markov transitions**: how often each direction followed the
  most recent direction inside the window.

Both are Laplace-smoothed (``smoothing``) and mixed with ``markov_weight``.
With ``decay=1, smoothing=0, markov_weight=0`` it reduces to plain frequency:
8 RIGHT moves out of the last 10 gives ``P(RIGHT) = 0.8``.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from maze import Direction, Maze, Position


def _normalize(scores: Dict[Direction, float]) -> Dict[Direction, float]:
    total = sum(scores.values())
    if total <= 0:
        return {d: 1.0 / len(scores) for d in scores}
    return {d: v / total for d, v in scores.items()}


class MovementPredictor:
    def __init__(
        self,
        window: int = 10,
        decay: float = 0.9,
        smoothing: float = 0.5,
        markov_weight: float = 0.4,
    ) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        if smoothing < 0:
            raise ValueError("smoothing must be >= 0")
        if not 0 <= markov_weight <= 1:
            raise ValueError("markov_weight must be in [0, 1]")
        self.window = window
        self.decay = decay
        self.smoothing = smoothing
        self.markov_weight = markov_weight
        self._history: Deque[Direction] = deque(maxlen=window)
        self.predictions = 0
        self.hits = 0

    # ------------------------------------------------------------------ state
    @property
    def history(self) -> Tuple[Direction, ...]:
        return tuple(self._history)

    @property
    def accuracy(self) -> float:
        """Share of recorded moves that were the model's top prediction."""
        return self.hits / self.predictions if self.predictions else 0.0

    def clear_history(self) -> None:
        self._history.clear()

    def reset(self) -> None:
        self.clear_history()
        self.predictions = self.hits = 0

    def record(self, direction: Direction, maze: Optional[Maze] = None, position: Optional[Position] = None) -> None:
        """Log a move. If ``maze``/``position`` are given, also score the prediction
        the model would have made *before* seeing this move."""
        if maze is not None and position is not None and self._history:
            probs = self.direction_probabilities(maze, position)
            if probs:
                guess = self._argmax(probs, list(self._history))
                self.predictions += 1
                self.hits += int(guess == direction)
        self._history.append(direction)

    # ------------------------------------------------------------ probabilities
    def direction_probabilities(self, maze: Maze, position: Position) -> Dict[Direction, float]:
        """P(next direction) for each direction that is not blocked by a wall."""
        return self._probabilities(maze.valid_directions(position), list(self._history))

    def predict_next_direction(self, maze: Maze, position: Position) -> Optional[Direction]:
        probs = self.direction_probabilities(maze, position)
        return self._argmax(probs, list(self._history)) if probs else None

    def predict_position(self, maze: Maze, position: Position, lookahead: int = 4) -> Position:
        """Most likely cell after ``lookahead`` moves (greedy roll-out).

        Returns ``position`` itself while there is no history to learn from.
        """
        history = list(self._history)
        if not history:
            return position
        pos = position
        for _ in range(max(0, lookahead)):
            valid = maze.valid_directions(pos)
            if not valid:
                break
            probs = self._probabilities(valid, history)
            best = self._argmax(probs, history)
            history = (history + [best])[-self.window:]
            pos = best.step(pos)
        return pos

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _argmax(probs: Dict[Direction, float], history: Sequence[Direction]) -> Direction:
        last = history[-1] if history else None
        return max(probs, key=lambda d: (round(probs[d], 12), d == last))

    def _probabilities(self, valid: List[Direction], history: Sequence[Direction]) -> Dict[Direction, float]:
        if not valid:
            return {}
        freq = {d: self.smoothing for d in valid}
        for age, d in enumerate(reversed(history)):
            if d in freq:
                freq[d] += self.decay ** age
        p_freq = _normalize(freq)
        if not history or self.markov_weight == 0:
            return p_freq

        previous = history[-1]
        trans = {d: self.smoothing for d in valid}
        for a, b in zip(history, history[1:]):
            if a == previous and b in trans:
                trans[b] += 1.0
        p_markov = _normalize(trans)
        w = self.markov_weight
        return {d: (1 - w) * p_freq[d] + w * p_markov[d] for d in valid}
