"""Tabular Q-learning for a ghost (optional / experimental).

State  : (clipped row offset to target, clipped col offset, wall bit-mask)
Actions: UP, DOWN, LEFT, RIGHT (only those not blocked by a wall)
Reward : +1 for getting closer (true maze distance), -1 for moving away,
         -0.1 per step, +20 when the target is caught.

Train and evaluate from the command line::

    python qlearning.py --episodes 2500 --out q_table.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from maps import load_maze
from maze import Direction, Maze, Position
from search_utils import distance_map

ACTIONS: Tuple[Direction, ...] = tuple(Direction)
State = Tuple[int, int, int]
CLIP = 6


class QLearningAgent:
    def __init__(
        self,
        alpha: float = 0.3,
        gamma: float = 0.9,
        epsilon: float = 0.2,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = rng or random.Random()
        self.q: Dict[State, List[float]] = {}

    # ------------------------------------------------------------------ states
    @staticmethod
    def encode_state(maze: Maze, ghost: Position, target: Position) -> State:
        dr = max(-CLIP, min(CLIP, target[0] - ghost[0]))
        dc = max(-CLIP, min(CLIP, target[1] - ghost[1]))
        mask = sum(1 << i for i, d in enumerate(ACTIONS) if maze.is_walkable(d.step(ghost)))
        return dr, dc, mask

    @staticmethod
    def _valid(state: State) -> List[int]:
        return [i for i in range(len(ACTIONS)) if state[2] >> i & 1]

    def _values(self, state: State) -> List[float]:
        return self.q.setdefault(state, [0.0] * len(ACTIONS))

    # ----------------------------------------------------------------- policy
    def choose(self, state: State, explore: bool = True) -> int:
        valid = self._valid(state)
        if not valid:
            raise ValueError("state has no valid action")
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(valid)
        values = self._values(state)
        best = max(values[i] for i in valid)
        return self.rng.choice([i for i in valid if values[i] == best])

    def best_action(self, state: State) -> Optional[Direction]:
        """Greedy action, or ``None`` when the state is unknown / undecided."""
        values = self.q.get(state)
        valid = self._valid(state)
        if values is None or not valid:
            return None
        scores = [values[i] for i in valid]
        if max(scores) - min(scores) < 1e-9:
            return None
        return ACTIONS[valid[scores.index(max(scores))]]

    def update(self, state: State, action: int, reward: float, next_state: State, done: bool) -> None:
        values = self._values(state)
        future = 0.0
        if not done:
            nxt = self._values(next_state)
            valid = self._valid(next_state)
            future = max((nxt[i] for i in valid), default=0.0)
        values[action] += self.alpha * (reward + self.gamma * future - values[action])

    # -------------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        payload = {",".join(map(str, k)): v for k, v in self.q.items()}
        Path(path).write_text(json.dumps({"table": payload}), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "QLearningAgent":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        agent = cls(epsilon=0.0)
        for key, values in data["table"].items():
            dr, dc, mask = (int(x) for x in key.split(","))
            agent.q[(dr, dc, mask)] = [float(v) for v in values]
        return agent


# ------------------------------------------------------------------ simulation
def _player_step(maze: Maze, pos: Position, last: Optional[Direction], rng: random.Random) -> Tuple[Position, Optional[Direction]]:
    """Random walk with momentum (stand-in for a human player)."""
    valid = maze.valid_directions(pos)
    if not valid:
        return pos, last
    if last in valid and rng.random() < 0.7:
        choice = last
    else:
        options = [d for d in valid if last is None or d != last.opposite] or valid
        choice = rng.choice(options)
    return choice.step(pos), choice


def train(
    mazes: Sequence[Maze],
    episodes: int = 2500,
    max_steps: int = 80,
    seed: int = 0,
    verbose: bool = True,
) -> QLearningAgent:
    rng = random.Random(seed)
    agent = QLearningAgent(rng=rng)
    cells = {id(m): m.walkable_cells() for m in mazes}
    for ep in range(episodes):
        agent.epsilon = max(0.05, 0.5 * (1 - ep / episodes))
        maze = rng.choice(mazes)
        pac, ghost = rng.sample(cells[id(maze)], 2)
        pac_dir: Optional[Direction] = None
        for _ in range(max_steps):
            dist = distance_map(maze, pac)
            if ghost not in dist:
                break
            state = agent.encode_state(maze, ghost, pac)
            action = agent.choose(state)
            new_ghost = ACTIONS[action].step(ghost)
            reward = float(dist[ghost] - dist[new_ghost]) - 0.1
            done = new_ghost == pac
            if not done:
                pac, pac_dir = _player_step(maze, pac, pac_dir, rng)
                done = new_ghost == pac
            if done:
                reward += 20.0
            agent.update(state, action, reward, agent.encode_state(maze, new_ghost, pac), done)
            ghost = new_ghost
            if done:
                break
        if verbose and (ep + 1) % max(1, episodes // 5) == 0:
            print(f"  episode {ep + 1}/{episodes}  states learned: {len(agent.q)}")
    agent.epsilon = 0.0
    return agent


def evaluate(agent: Optional[QLearningAgent], mazes: Sequence[Maze], episodes: int = 300, max_steps: int = 80, seed: int = 123) -> Tuple[float, float]:
    """Return ``(catch_rate, mean_steps)``. ``agent=None`` is a random ghost."""
    rng = random.Random(seed)
    caught = 0
    steps_total = 0
    for _ in range(episodes):
        maze = rng.choice(mazes)
        pac, ghost = rng.sample(maze.walkable_cells(), 2)
        pac_dir: Optional[Direction] = None
        for step in range(1, max_steps + 1):
            valid = maze.valid_directions(ghost)
            if agent is None:
                move = rng.choice(valid)
            else:
                state = agent.encode_state(maze, ghost, pac)
                move = ACTIONS[agent.choose(state, explore=False)]
            ghost = move.step(ghost)
            if ghost != pac:
                pac, pac_dir = _player_step(maze, pac, pac_dir, rng)
            if ghost == pac:
                caught += 1
                steps_total += step
                break
        else:
            steps_total += max_steps
    return caught / episodes, steps_total / episodes


def default_training_mazes() -> List[Maze]:
    return [
        load_maze("classic"),
        load_maze("arena"),
        load_maze("generated", seed=1, rows=15, cols=21),
        load_maze("generated", seed=2, rows=15, cols=21),
        load_maze("generated", seed=3, rows=21, cols=31),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Q-learning ghost.")
    parser.add_argument("--episodes", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="q_table.json")
    args = parser.parse_args()

    mazes = default_training_mazes()
    print(f"Training on {len(mazes)} mazes for {args.episodes} episodes...")
    agent = train(mazes, episodes=args.episodes, seed=args.seed)
    agent.save(args.out)
    rate, steps = evaluate(agent, mazes)
    base_rate, base_steps = evaluate(None, mazes)
    print(f"Saved {args.out} ({len(agent.q)} states)")
    print(f"Q-ghost     : catch rate {rate:.0%}, mean steps {steps:.1f}")
    print(f"Random ghost: catch rate {base_rate:.0%}, mean steps {base_steps:.1f}")


if __name__ == "__main__":
    main()
