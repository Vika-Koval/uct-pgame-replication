# UCT replication on P-game trees

A partial replication of the random-game-tree experiments in Kocsis and
Szepesvári, [Bandit Based Monte-Carlo Planning](https://doi.org/10.1007/11871842_29)
(ECML 2006, Section 3.1). The project compares alpha-beta search, uniform
Monte Carlo, Monte Carlo with minimax backups, and two UCT exploration rules.

- `pgame_uct.py` generates trees, runs the search algorithms, and includes correctness checks.
- `make_plots.py` regenerates the report figures from the included JSON results.
- `fig2*_results_*.json` contains matched-budget comparisons. The files with
  `_paper` use the depth-dependent UCT rule and the others use UCB1.
- `fig3_paper_results_B*.json` contains the depth-dependent UCT scaling runs.

## Run the checks and plot the saved results

Tested with Python 3.12.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python pgame_uct.py test
python make_plots.py
```

## Rerun the experiments

The first loop uses 30 trees per shape, split over three seed ranges, and
four stochastic runs per tree. The second uses 12 trees per shape and
four runs per tree. These commands overwrite the corresponding JSON files.

```sh
for seed in 0 100 200; do
  for bias in ucb1 paper; do
    python pgame_uct.py fig2 10 4 30000 "$seed" "$bias"
  done
done
for b in 2 4 8; do
  python pgame_uct.py fig3 12 4 "$b" paper
done
python make_plots.py
```

## Binary-tree follow-up

The follow-up uses 200 additional binary trees and four runs per tree.
It records MC and depth-dependent UCT failures per tree and the exact
uniform-rollout ranking of root moves. Trees with two optimal moves
contribute zero errors. The plot shows pointwise 95% intervals from a
bootstrap that resamples entire trees.

```sh
python binary_followup.py --workers 4
python make_plots.py
```

## Expanded experiments (200 trees per shape)

The expanded run includes the original comparison and scaling seeds. The
comparison uses seeds 0–9, 100–109, and 200–379. The scaling runs use
5000–5199. Each tree keeps its own JSON checkpoint under `results_200/trees/`.
Rerunning with the same source files and NumPy version skips completed trees.
The pilot uses six of the final seeds per shape and can be reused by the
full run. Use one runner invocation at a time for this output directory.

```sh
python pgame_uct.py test
python rerun_experiments.py --pilot --workers 8  # optional
python rerun_experiments.py --workers 8
python analyze_rerun.py
pdflatex Replication_Report.tex
pdflatex Replication_Report.tex
```

The analysis checks the historical overlap against the saved results and
writes `results_200/summary.json`, the report figures, and the LaTeX tables.
It uses a fixed-seed tree-level bootstrap for overall and unique-optimum
comparison curves and for the scaling thresholds. The latter are censored
when the failure criterion is unmet by the largest recorded budget.
