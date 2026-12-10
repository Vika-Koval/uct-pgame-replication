"""Follow-up on binary P-games, with tree-level failure counts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

from pgame_uct import CHECKPOINTS, PGame, run_mc, run_uct

SEEDS = range(10000, 10200)
BUDGETS = [n for n in CHECKPOINTS if n <= 30000]
RUNS = 4
RESULTS = Path("binary_followup_results.json")


def evaluate_tree(seed):
    game = PGame(2, 20, seed)
    optimal = int(game.correct.sum())
    counts = {method: [0] * len(BUDGETS) for method in ("MC", "UCT")}
    # Every legal recommendation is optimal on tied binary roots.
    if optimal == 1:
        for run in range(RUNS):
            for method_id, method in enumerate(counts):
                random.seed((seed * RUNS + run) * len(counts) + method_id)
                moves = (run_mc(game, BUDGETS) if method == "MC"
                         else run_uct(game, BUDGETS, bias="paper"))
                for i, move in enumerate(moves):
                    counts[method][i] += int(game.failed(move))

    # Exact expectation of a uniform continuation after each first move.
    # Sum integer signs to detect equality exactly.
    totals = game.sign.reshape(2, -1).sum(axis=1)
    best_uniform = totals == totals.max()
    uniform_limit = float((~game.correct[best_uniform]).mean())
    return {"seed": seed, "optimal_moves": optimal, "errors": counts,
            "uniform_limit": uniform_limit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        trees = list(pool.map(evaluate_tree, SEEDS))
    result = {"B": 2, "D": 20, "runs": RUNS, "checkpoints": BUDGETS, "trees": trees}
    RESULTS.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
