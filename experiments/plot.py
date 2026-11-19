"""Draw the figures from the CSV files in results/, and print the summary tables."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qvc.data import DATASETS, load_dataset

ROOT = Path(__file__).parents[1]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
INK, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#cccccc",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "axes.axisbelow": True, "axes.titlesize": 11, "lines.linewidth": 2, "lines.markersize": 6,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def load(name, *keys):
    """Group the rows of a results file: {key values: {column: array over seeds}}."""
    groups = defaultdict(lambda: defaultdict(list))
    with open(ROOT / "results" / f"{name}.csv") as f:
        for row in csv.DictReader(f):
            group = groups[tuple(row.pop(k) for k in keys)]
            for column, value in row.items():
                group[column].append(float(value))
    return {k: {c: np.array(v) for c, v in g.items()} for k, g in groups.items()}


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.png")
    plt.close(fig)


def plot_datasets():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    for ax, dataset in zip(axes, DATASETS):
        X_train, _, y_train, _ = load_dataset(dataset, seed=0)
        for label, color, marker in ((0, BLUE, "o"), (1, ORANGE, "^")):
            ax.scatter(*X_train[y_train == label].T, s=18, c=color, marker=marker,
                       edgecolors="white", linewidths=0.4)
        ax.set_title(dataset.capitalize(), loc="left")
        ax.set(xticks=[], yticks=[], aspect="equal")
    fig.tight_layout()
    plt.show()


def plot_compare():
    data = load("compare", "dataset", "model")
    names = list(dict.fromkeys(model for _, model in data))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True, sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        for y, name in enumerate(names):
            values = data[dataset, name]["test_accuracy"] * 100
            color = BLUE if name.startswith("Quantum") else GRAY
            ax.scatter(values, np.full(len(values), y), s=18, color=color, alpha=0.35, linewidths=0)
            ax.scatter(values.mean(), y, s=80, color=color, edgecolors="white", linewidths=1.5, zorder=3)
            ax.annotate(f"{values.mean():.1f}", (values.mean(), y), (0, 8),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set_title(dataset.capitalize(), loc="left")
        ax.set_xlabel("Test accuracy (%)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(names)), names, color=INK)
    axes[0].set_ylim(len(names) - 0.5, -0.7)
    fig.tight_layout()
    save(fig, "comparison")

    print("| Model | " + " | ".join(d.capitalize() for d in DATASETS) + " |")
    for name in names:
        cells = [data[d, name]["test_accuracy"] * 100 for d in DATASETS]
        print(f"| {name} | " + " | ".join(f"{c.mean():.1f} ± {c.std(ddof=1):.1f}" for c in cells) + " |")


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    plot_compare()
