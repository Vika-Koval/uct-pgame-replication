"""Draw report figures from the P-game JSON outputs in this directory."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_runs(pattern):
    return [json.loads(path.read_text()) for path in sorted(Path(".").glob(pattern))]


def pooled_curve(rows, method):
    weights = [r["trees"] * (1 if method == "AB" else r["runs"]) for r in rows]
    return np.average([r["fail"][method] for r in rows], axis=0, weights=weights)


def plot_comparison():
    paper = read_runs("fig2_paper_results_*.json")
    standard = read_runs("fig2_results_*.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    styles = {"AB": ("#333333", "s-"), "MC": ("#166bb0", "o-"),
              "MMMC": ("#347644", "^-"), "UCT": ("#b02b28", "d-")}
    for j, ax in enumerate(axes):
        rows = [chunk[j] for chunk in paper]
        cfg = rows[0]
        cps = cfg["checkpoints"]
        assert all(row["checkpoints"] == cps and
                   (row["B"], row["D"]) == (cfg["B"], cfg["D"]) for row in rows)
        print(f"B={cfg['B']}, D={cfg['D']}, budgets={cps}")
        for method, (color, style) in styles.items():
            values = pooled_curve(rows, method)
            label = "UCT (depth-dependent)" if method == "UCT" else method
            ax.plot(cps, values * 100, style, color=color, label=label, ms=4)
            print(label, np.round(100 * values, 2).tolist())
        values = pooled_curve([chunk[j] for chunk in standard], "UCT")
        ax.plot(cps, values * 100, "x--", color="#824293", label="UCT (UCB1)", ms=5)
        print("UCT (UCB1)", np.round(100 * values, 2).tolist())
        ax.set(xscale="log", title=f"B = {cfg['B']}, D = {cfg['D']}",
               xlabel="Leaf budget", ylabel="Failure rate (%)", ylim=(-2, 83))
        ax.grid(alpha=.22)
        ax.legend(fontsize=8)
    fig.savefig("fig2_paper_replication.png", dpi=200)
    plt.close(fig)


def plot_scaling():
    data = [row for batch in read_runs("fig3_paper_results_B*.json") for row in batch]
    fig, ax = plt.subplots(figsize=(6.1, 3.6), layout="constrained")
    colors = {2: "#166bb0", 4: "#ba611f", 8: "#347644"}
    for B, color in colors.items():
        rows = sorted((r for r in data if r["B"] == B), key=lambda r: r["D"])
        x = [B ** (r["D"] / 2) for r in rows]
        y = [r["iters"] if r["iters"] is not None else np.nan for r in rows]
        ax.plot(x, y, "o-", color=color, label=f"B = {B}")
        for r, scale in zip(rows, x):
            if r["iters"] is None:
                ax.scatter(scale, r["max_iters"], marker="^", facecolors="none",
                           edgecolors=color)
            print(B, r["D"], r["iters"], r["max_iters"])
    xs = np.geomspace(8, 512)
    ax.plot(xs, xs, ":", color="#333333", label=r"Reference: $y=B^{D/2}$")
    ax.set(xscale="log", yscale="log", xlabel=r"$B^{D/2}$",
           ylabel="First sustained budget at ≤5% error")
    ax.grid(alpha=.22, which="both")
    ax.legend(fontsize=8)
    fig.savefig("fig3_paper_replication.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot_comparison()
    plot_scaling()
