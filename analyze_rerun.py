"""Validate tree checkpoints and generate the updated report's figures and tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rerun_experiments import (
    OUTPUT, COMPARISON, SCALING, METHODS, RUNS, budgets, checkpoint_path, seeds_for,
)

RESAMPLES = 10000
SCALE_TARGET = 0.05
LABELS = {"AB": "AB", "MC": "MC", "MMMC": "MMMC", "UCT UCB1": "UCT (UCB1)",
          "UCT depth": "UCT (depth-dependent)"}
STYLES = {"AB": ("#333333", "s"), "MC": ("#166bb0", "o"), "MMMC": ("#347644", "^"),
          "UCT UCB1": ("#824293", "x"), "UCT depth": ("#b02b28", "D")}


def load(study, shape):
    cps = np.array(budgets(study, *shape))
    seeds = seeds_for(study)
    rows = [json.loads(checkpoint_path((study, *shape, seed)).read_text()) for seed in seeds]
    methods = METHODS if study == "comparison" else METHODS[-1:]
    assert [r["seed"] for r in rows] == list(seeds)
    assert all(set(r["errors"]) == set(methods) for r in rows)
    k = np.array([r["optimal_moves"] for r in rows])
    leaves = np.array([r["ab_leaves"] for r in rows])
    b, d = shape
    assert np.all((k >= 1) & (k <= b))
    assert np.all((leaves > 0) & (leaves <= b ** d))
    rates = {}
    if study == "comparison":
        rates["AB"] = (cps < leaves[:, None]) * (1 - k[:, None] / b)
    for method in methods:
        counts = np.array([r["errors"][method] for r in rows])
        assert counts.shape == (len(rows), len(cps))
        assert np.issubdtype(counts.dtype, np.integer) and np.all((counts >= 0) & (counts <= RUNS))
        assert not counts[k == b].any()
        rates[method] = counts / RUNS
    return cps, k, rates


def bootstrap_weights(rng, n):
    return rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES).astype(float) / n


def summarize(curves, weights):
    bands = {}
    for method, curve in curves.items():
        mean = curve.mean(axis=0)
        lo, hi = np.quantile(weights @ curve, [0.025, 0.975], axis=0)
        bands[method] = {"mean": mean.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
    return bands


def plot_comparison(rng):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.9), sharex=True, sharey=True,
                             layout="constrained")
    summary = []
    for (b, d), col in zip(COMPARISON, axes.T):
        cps, k, rates = load("comparison", (b, d))
        item = {"B": b, "D": d, "budgets": cps.tolist()}
        for ax, (subset, mask) in zip(col, (("all", k >= 1), ("unique", k == 1))):
            sample = {method: curve[mask] for method, curve in rates.items()}
            n = int(mask.sum())
            weights = bootstrap_weights(rng, n)
            bands = summarize(sample, weights)
            item[subset] = {"trees": n, "curves": bands, "depth_minus_mc":
                            summarize({"diff": sample["UCT depth"] - sample["MC"]},
                                      weights)["diff"]}
            for method, band in bands.items():
                color, marker = STYLES[method]
                ax.plot(cps, np.array(band["mean"]) * 100, color=color, marker=marker,
                        ms=3, label=LABELS[method])
                ax.fill_between(cps, np.array(band["lo"]) * 100, np.array(band["hi"]) * 100,
                                color=color, alpha=.12)
            group = "all" if subset == "all" else "unique optimum"
            ax.set(xscale="log", title=f"$B={b}, D={d}$ · {group} ($n={n}$)")
            ax.grid(alpha=.22)
        col[-1].set_xlabel("Leaf budget")
        summary.append(item)
    for ax in axes[:, 0]:
        ax.set_ylabel("Failure rate (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
    fig.get_layout_engine().set(rect=(0, .065, 1, .935))
    fig.savefig(OUTPUT / "comparison.pdf")
    plt.close(fig)
    return summary


def threshold_indices(curves):
    # A checkpoint must satisfy the condition at every later checkpoint too.
    # Count up through the last violation and keep len(checkpoints) as a sentinel.
    return np.where(curves > SCALE_TARGET + 1e-12, np.arange(curves.shape[-1]) + 1, 0).max(axis=-1)


def plot_scaling(rng):
    fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    summary = []
    for b, d in SCALING:
        cps, _, rates = load("scaling", (b, d))
        curve = rates["UCT depth"]
        weights = bootstrap_weights(rng, len(curve))
        mean = curve.mean(axis=0)
        replicas = weights @ curve
        indices = np.sort(threshold_indices(replicas))
        lo, hi = np.quantile(indices, [0.025, 0.975], method="inverted_cdf")
        band_lo, band_hi = np.quantile(replicas, [0.025, .975], axis=0)
        def budget(index):
            return int(cps[index]) if index < len(cps) else None

        summary.append({"B": b, "D": d, "budgets": cps.tolist(),
                        "threshold": budget(threshold_indices(mean)),
                        "lo": budget(lo), "hi": budget(hi),
                        "curve": {"mean": mean.tolist(), "lo": band_lo.tolist(),
                                  "hi": band_hi.tolist()}})
    for b, color in ((2, "#166bb0"), (4, "#ba611f"), (8, "#347644")):
        rows = [r for r in summary if r["B"] == b]
        x = [b ** (r["D"] / 2) for r in rows]
        y = [r["threshold"] or np.nan for r in rows]
        ax.plot(x, y, "o-", color=color, label=f"$B={b}$")
        for pos, row in zip(x, rows):
            cap = row["budgets"][-1]
            ax.vlines(pos, row["lo"] or cap, row["hi"] or cap, color=color, alpha=.5)
            if row["hi"] is None:
                ax.scatter(pos, cap, marker="^", facecolor="none", edgecolor=color)
    ref = np.geomspace(8, 512)
    ax.plot(ref, ref, ":", color="#333333", label=r"$y=B^{D/2}$")
    ax.set(xscale="log", yscale="log", xlabel=r"$B^{D/2}$",
           ylabel="Leaf budget for sustained ≤5% failure")
    ax.legend(fontsize=8)
    ax.grid(alpha=.22, which="both")
    fig.savefig(OUTPUT / "scaling.pdf")
    plt.close(fig)
    return summary


def legacy_comparison():
    new = {}
    paper = [json.loads(p.read_text()) for p in sorted(Path(".").glob("fig2_paper_results_*.json"))]
    standard = [json.loads(p.read_text()) for p in sorted(Path(".").glob("fig2_results_*.json"))]
    for i, shape in enumerate(COMPARISON):
        rows = [batch[i] for batch in paper]
        old_ucb1 = [batch[i] for batch in standard]
        new[f"{shape[0]}-{shape[1]}"] = {
            method: np.average([row["fail"][key] for row in batch], axis=0,
                               weights=[row["trees"] for row in batch]).tolist()
            for method, batch, key in (("AB", rows, "AB"), ("MC", rows, "MC"),
                                       ("MMMC", rows, "MMMC"), ("UCT depth", rows, "UCT"),
                                       ("UCT UCB1", old_ucb1, "UCT"))
        }
    return new


def check_historical_overlap(old_comp, old_scale):
    # Both enlarged samples deliberately include the previous trees and runs.
    for shape in COMPARISON:
        _, _, rates = load("comparison", shape)
        b, d = shape
        for method, curve in rates.items():
            np.testing.assert_allclose(curve[:30].mean(axis=0), old_comp[f"{b}-{d}"][method],
                                       rtol=0, atol=1e-12)
    for shape in SCALING:
        cps, _, rates = load("scaling", shape)
        index = threshold_indices(rates["UCT depth"][:12].mean(axis=0))
        threshold = int(cps[index]) if index < len(cps) else None
        assert threshold == old_scale[shape], (shape, threshold, old_scale[shape])


def tables(comparison, scaling, old_comp, old_scale):
    lines = [r"\begin{tabular}{llrrr}", r"\hline",
             r"Shape & Method & Original (30) & Expanded (200) & Unique optimum \\", r"\hline"]
    for entry in comparison:
        b, d = entry["B"], entry["D"]
        old = old_comp[f"{b}-{d}"]
        for method in STYLES:
            cols = [f"{100 * old[method][-1]:.2f}"]
            for group in ("all", "unique"):
                band = entry[group]["curves"][method]
                mean, lo, hi = (100 * band[key][-1] for key in ("mean", "lo", "hi"))
                cols.append(f"{mean:.2f} [{lo:.2f}, {hi:.2f}]")
            lines.append(f"$({b},{d})$ & {LABELS[method]} & " + " & ".join(cols) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (OUTPUT / "comparison_table.tex").write_text("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{rrrrr}", r"\hline",
             r"$B$ & $D$ & Original (12) & Expanded (200) & 95\% interval \\", r"\hline"]
    for r in scaling:
        b, d = r["B"], r["D"]
        cap = r["budgets"][-1]
        def format_budget(value):
            return str(value) if value is not None else f"$>{cap}$"
        interval = f"[{format_budget(r['lo'])}, {format_budget(r['hi'])}]"
        lines.append(f"{b} & {d} & {format_budget(old_scale[(b, d)])} & "
                     f"{format_budget(r['threshold'])} & {interval}" + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (OUTPUT / "scaling_table.tex").write_text("\n".join(lines) + "\n")


def main():
    rng = np.random.default_rng(2026)
    comparison = plot_comparison(rng)
    scaling = plot_scaling(rng)
    old_comp = legacy_comparison()
    old_scale = {(r["B"], r["D"]): r["iters"]
                 for p in Path(".").glob("fig3_paper_results_B*.json")
                 for r in json.loads(p.read_text())}
    check_historical_overlap(old_comp, old_scale)
    tables(comparison, scaling, old_comp, old_scale)
    (OUTPUT / "summary.json").write_text(json.dumps(
        {"comparison": comparison, "scaling": scaling, "legacy_comparison": old_comp,
         "legacy_scaling": {f"{b}-{d}": budget for (b, d), budget in old_scale.items()}},
        indent=2) + "\n")


if __name__ == "__main__":
    main()
