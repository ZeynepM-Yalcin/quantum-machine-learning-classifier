"""Draw the datasets as scatter plots so we can see what we're classifying."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qvc.data import DATASETS, load_dataset

ROOT = Path(__file__).parents[1]
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#cccccc",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "axes.axisbelow": True, "axes.titlesize": 11, "lines.linewidth": 2, "lines.markersize": 6,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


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


if __name__ == "__main__":
    plot_datasets()
