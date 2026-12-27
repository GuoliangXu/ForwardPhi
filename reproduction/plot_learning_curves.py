"""Plot pointwise 95% intervals from the learning-curve checkpoint summaries."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

RECORDS = Path(__file__).resolve().parent / "records" / "learning_curves.csv"
# The two policies coincide on pair_d3. Use open circles and crosses to show both.
SERIES = [
    (
        "saci_phi_interaction_exact",
        "Shapley-credit trained policy",
        dict(color="#0072B2", ls="-", marker="o", ms=5.5, mfc="white", zorder=3),
    ),
    (
        "grpo_no_shapley",
        "no-Shapley GRPO",
        dict(color="#D55E00", ls="--", marker="x", ms=3.5, zorder=4),
    ),
    (
        "greedy_voi",
        "exact Greedy VOI",
        dict(color="#777777", ls=":", marker="s", ms=3, zorder=2),
    ),
]


def plot(output):
    data = pd.read_csv(RECORDS)
    n = data.n_runs
    data["ci"] = t.ppf(0.975, n - 1) * data.accuracy_sd / np.sqrt(n)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.9))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.32, top=0.84, wspace=0.30)
    for ax, task, title, ticks, limits in [
        (
            axes[0],
            "r4_parity",
            "R4 parity ($B=4$)",
            [50, 100, 200, 400, 1000],
            (0.25, 0.97),
        ),
        (
            axes[1],
            "pair_d3",
            "pair_d3 ($B=3$)",
            [25, 50, 100, 200, 400, 800],
            (0.55, 0.78),
        ),
    ]:
        for method, label, style in SERIES:
            rows = data[(data.benchmark == task) & (data.method == method)].sort_values(
                "episodes"
            )
            x, y, half = rows[["episodes", "accuracy", "ci"]].to_numpy().T
            ax.fill_between(
                x, y - half, y + half, color=style["color"], alpha=0.15, lw=0
            )
            ax.plot(x, y, label=label, linewidth=1.3, **style)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Training episodes", fontsize=10.5, labelpad=6)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(*limits)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    axes[0].set_ylabel("Accuracy", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.52, 0.015),
        fontsize=10,
        handlelength=2.0,
        handletextpad=0.5,
        columnspacing=1.3,
    )
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
