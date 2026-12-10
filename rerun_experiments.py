"""Repeat the original P-game experiments with resumable tree-level output."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np
import pgame_uct as search

OUTPUT = Path("results_200")
RUNS = 4
COMPARISON = ((2, 20), (8, 8))
SCALING = ((2, 6), (2, 8), (2, 10), (2, 12), (2, 14), (2, 16),
           (4, 4), (4, 6), (4, 8), (8, 2), (8, 4), (8, 6))
METHODS = ("MC", "MMMC", "UCT UCB1", "UCT depth")
# Include the original 30 comparison trees and then extend the sample.
COMPARISON_SEEDS = (*range(10), *range(100, 110), *range(200, 380))
SCALING_SEEDS = tuple(range(5000, 5200))


def budgets(study, branching, depth):
    if study == "comparison":
        return [n for n in search.CHECKPOINTS if n <= 30000]
    cap = int(min(100000, max(300, 40 * branching ** (depth / 2))))
    return search.fine_checkpoints(cap)


def seeds_for(study):
    return COMPARISON_SEEDS if study == "comparison" else SCALING_SEEDS


def checkpoint_path(task):
    study, branching, depth, seed = task
    return OUTPUT / "trees" / f"{study}_{branching}_{depth}" / f"{seed}.json"


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, separators=(",", ":")) + "\n")
    temporary.replace(path)


def evaluate_tree(task):
    study, branching, depth, seed = task
    game = search.PGame(branching, depth, seed)
    checkpoints = budgets(study, branching, depth)
    methods = METHODS if study == "comparison" else METHODS[-1:]
    counts = {method: [0] * len(checkpoints) for method in methods}
    leaves, move = search.alphabeta(game)
    if game.failed(move):
        raise RuntimeError(f"Alpha-beta disagrees with exact minimax on {task}")

    for run in range(RUNS):
        if study == "comparison":
            chunk = seed // 100 * 100
            random.seed(chunk * 1000003 + (seed - chunk) * 1009 + run)
            mc = search.run_mc(game, checkpoints)
            mmmc = search.run_mmmc(game, checkpoints)
            state = random.getstate()
            ucb1 = search.run_uct(game, checkpoints, "ucb1")
            random.setstate(state)
            depth_uct = search.run_uct(game, checkpoints, "paper")
            recommendations = zip(methods, (mc, mmmc, ucb1, depth_uct))
        else:
            random.seed(5000 * 1000003 + (seed - 5000) * 1009 + run)
            recommendations = [("UCT depth", search.run_uct(game, checkpoints, "paper"))]
        for method, moves in recommendations:
            for i, move in enumerate(moves):
                counts[method][i] += int(game.failed(move))

    record = {"seed": seed, "optimal_moves": int(game.correct.sum()),
              "ab_leaves": leaves, "errors": counts}
    write_json(checkpoint_path(task), record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pilot", action="store_true", help="run six trees per shape")
    args = parser.parse_args()
    if args.workers < 2:
        parser.error("--workers must be at least 2")
    OUTPUT.mkdir(exist_ok=True)
    metadata = {
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "search_sha256": sha256(Path(search.__file__).read_bytes()).hexdigest(),
        "numpy": np.__version__,
        "runs": RUNS,
    }
    manifest = OUTPUT / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise RuntimeError("Checkpoint manifest differs from the current runner or search.")
    else:
        write_json(manifest, metadata)

    tasks = []
    for study, shapes in (("comparison", COMPARISON), ("scaling", SCALING)):
        seeds = seeds_for(study)
        if args.pilot:
            seeds = seeds[::33][:6]
        for branching, depth in shapes:
            for seed in seeds:
                task = (study, branching, depth, seed)
                path = checkpoint_path(task)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    tasks.append(task)

    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, _ in enumerate(pool.map(evaluate_tree, tasks, chunksize=1), 1):
            if index % 50 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} tree jobs collected ({time.monotonic()-started:.1f} s)",
                      flush=True)
    print(f"Completed {len(tasks)} tree jobs in {time.monotonic()-started:.2f} s.", flush=True)


if __name__ == "__main__":
    main()
