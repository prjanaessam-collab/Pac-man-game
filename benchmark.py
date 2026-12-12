"""Compare all search algorithms: path length, nodes expanded, run time.

    python benchmark.py                  # default run
    python benchmark.py --pairs 100 --repeats 5 --out results

Writes ``benchmark.csv`` and ``benchmark.md`` into ``--out``.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from algorithms import ALGORITHMS, OPTIMAL
from maps import generate_layout, load_maze
from maze import Maze, Position
from search_utils import validate_path


@dataclass
class Row:
    map_name: str
    algorithm: str
    pairs: int
    avg_path: float
    avg_nodes: float
    avg_time_ms: float
    optimal_pct: float
    valid_pct: float


def benchmark_mazes() -> Dict[str, Maze]:
    def gen(rows: int, cols: int, seed: int, loops: float, name: str) -> Maze:
        maze = Maze(generate_layout(rows, cols, seed, loops), name=name)
        maze.validate()
        return maze

    return {
        "classic": load_maze("classic"),
        "arena": load_maze("arena"),
        "perfect-31x21": gen(21, 31, 1, 0.0, "perfect-31x21"),
        "loops-31x21": gen(21, 31, 2, 0.12, "loops-31x21"),
        "loops-41x31": gen(31, 41, 3, 0.06, "loops-41x31"),
    }


def random_pairs(maze: Maze, count: int, rng: random.Random) -> List[Tuple[Position, Position]]:
    cells = maze.walkable_cells()
    return [tuple(rng.sample(cells, 2)) for _ in range(count)]  # type: ignore[misc]


def run_benchmark(mazes: Dict[str, Maze], pairs: int = 50, repeats: int = 3, seed: int = 0) -> List[Row]:
    rng = random.Random(seed)
    rows: List[Row] = []
    for name, maze in mazes.items():
        samples = random_pairs(maze, pairs, rng)
        stats = {algo: {"path": [], "nodes": [], "time": [], "optimal": 0, "valid": 0} for algo in ALGORITHMS}
        for start, goal in samples:
            reference = ALGORITHMS["BFS"](maze, start, goal)
            for algo, fn in ALGORITHMS.items():
                best_time = float("inf")
                for _ in range(repeats):
                    result = fn(maze, start, goal)
                    best_time = min(best_time, result.time_ms)
                s = stats[algo]
                s["path"].append(len(result.path) - 1)
                s["nodes"].append(result.nodes_expanded)
                s["time"].append(best_time)
                s["valid"] += int(validate_path(maze, result.path, start, goal))
                s["optimal"] += int(len(result.path) == len(reference.path))
        for algo, s in stats.items():
            rows.append(Row(
                map_name=name,
                algorithm=algo,
                pairs=len(samples),
                avg_path=statistics.fmean(s["path"]),
                avg_nodes=statistics.fmean(s["nodes"]),
                avg_time_ms=statistics.fmean(s["time"]),
                optimal_pct=100 * s["optimal"] / len(samples),
                valid_pct=100 * s["valid"] / len(samples),
            ))
    return rows


HEADERS = ["Algorithm", "Avg path", "Avg nodes", "Avg time (ms)", "Optimal %", "Valid %"]


def _cells(row: Row) -> List[str]:
    return [row.algorithm, f"{row.avg_path:.1f}", f"{row.avg_nodes:.1f}",
            f"{row.avg_time_ms:.3f}", f"{row.optimal_pct:.0f}", f"{row.valid_pct:.0f}"]


def format_text(rows: Sequence[Row]) -> str:
    out: List[str] = []
    for name in dict.fromkeys(r.map_name for r in rows):
        group = [r for r in rows if r.map_name == name]
        table = [HEADERS] + [_cells(r) for r in group]
        widths = [max(len(line[i]) for line in table) for i in range(len(HEADERS))]
        out.append(f"\n== {name}  ({group[0].pairs} random start/goal pairs) ==")
        for i, line in enumerate(table):
            out.append("  ".join(cell.ljust(widths[j]) for j, cell in enumerate(line)))
            if i == 0:
                out.append("  ".join("-" * w for w in widths))
    out.append("\n" + summary(rows))
    return "\n".join(out)


def format_markdown(rows: Sequence[Row]) -> str:
    out = ["# Search algorithm benchmark\n"]
    for name in dict.fromkeys(r.map_name for r in rows):
        group = [r for r in rows if r.map_name == name]
        out.append(f"## {name} ({group[0].pairs} pairs)\n")
        out.append("| " + " | ".join(HEADERS) + " |")
        out.append("|" + "|".join(["---"] * len(HEADERS)) + "|")
        out.extend("| " + " | ".join(_cells(r)) + " |" for r in group)
        out.append("")
    out.append("## Summary\n")
    out.append(summary(rows))
    return "\n".join(out) + "\n"


def summary(rows: Sequence[Row]) -> str:
    lines = []
    for name in dict.fromkeys(r.map_name for r in rows):
        by_algo = {r.algorithm: r for r in rows if r.map_name == name}
        a, b = by_algo["A*"], by_algo["BFS"]
        saved = 100 * (1 - a.avg_nodes / b.avg_nodes) if b.avg_nodes else 0.0
        lines.append(f"- {name}: A* expanded {saved:.0f}% fewer nodes than BFS "
                     f"({a.avg_nodes:.0f} vs {b.avg_nodes:.0f}); both optimal: "
                     f"{a.optimal_pct:.0f}% / {b.optimal_pct:.0f}%")
    non_optimal = sorted({r.algorithm for r in rows if r.optimal_pct < 100})
    if non_optimal:
        lines.append(f"- Not always optimal: {', '.join(non_optimal)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    rows = run_benchmark(benchmark_mazes(), args.pairs, args.repeats, args.seed)
    print(format_text(rows))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "benchmark.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    (out / "benchmark.md").write_text(format_markdown(rows), encoding="utf-8")
    print(f"\nSaved {out / 'benchmark.csv'} and {out / 'benchmark.md'}")


if __name__ == "__main__":
    main()
