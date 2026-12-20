"""Draw the README figures from the CSV files in results/, and print the summary tables."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from qvc.classical import classical_models
from qvc.data import DATASETS, load_dataset
from qvc.quantum import QuantumClassifier

ROOT = Path(__file__).parents[1]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
INK, MUTED = "#191919", "#666666"
BLUES = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]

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


def plot_boundaries():
    grid = np.linspace(-2.0, 2.0, 150)
    xx, yy = np.meshgrid(grid, grid)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.4), sharex=True, sharey=True)
    for row, dataset in zip(axes, DATASETS):
        X_train, X_test, y_train, y_test = load_dataset(dataset, seed=0)
        classical = classical_models()
        models = {
            "Quantum": QuantumClassifier(),
            "SVM (RBF kernel)": classical["SVM (RBF kernel)"],
            "Logistic regression": classical["Logistic regression"],
        }
        for ax, (name, model) in zip(row, models.items()):
            model.fit(X_train, y_train)
            region = model.predict(points).reshape(xx.shape)
            ax.pcolormesh(xx, yy, region, cmap=ListedColormap(["#dbeafc", "#fde3d5"]), rasterized=True)
            for label, color, marker in ((0, BLUE, "o"), (1, ORANGE, "^")):
                ax.scatter(*X_test[y_test == label].T, s=16, c=color, marker=marker,
                           edgecolors="white", linewidths=0.4)
            ax.set(xlim=(-2, 2), ylim=(-2, 2), xticks=[], yticks=[], aspect="equal")
            ax.set_title(f"{name}: {model.score(X_test, y_test):.0%}", loc="left")
        row[0].set_ylabel(dataset.capitalize(), fontsize=12, color=INK)
    fig.tight_layout()
    save(fig, "boundaries")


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
    for d in DATASETS:
        for name in names[1:]:
            gap = (data[d, "Quantum"]["test_accuracy"] - data[d, name]["test_accuracy"]) * 100
            half = 2.262 * gap.std(ddof=1) / np.sqrt(len(gap))  # t value for 10 seeds
            print(f"{d}: quantum minus {name}: {gap.mean():+.1f} (95% CI {gap.mean()-half:+.1f} to {gap.mean()+half:+.1f})")


def plot_depth():
    data = load("depth", "dataset", "layers")
    depths = sorted({int(d) for _, d in data})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        for column, color, label in (("train_accuracy", GRAY, "Training data"),
                                     ("test_accuracy", BLUE, "New data")):
            mean = [data[dataset, str(d)][column].mean() * 100 for d in depths]
            ax.plot(depths, mean, "o-", color=color, label=label)
            print(f"depth {dataset} {column}:", dict(zip(depths, np.round(mean, 1).tolist())))
        ax.set_title(dataset.capitalize(), loc="left")
        ax.set_xlabel("Circuit layers")
        ax.set_xticks(depths)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "depth")


def plot_noise():
    data = load("noise", "shortened", "two_qubit_error", "layers")
    levels = sorted({p for _, p, _ in data}, key=float)
    depths = sorted({int(d) for _, _, d in data})
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), sharex=True, sharey="row")
    for column, shortened, title in ((0, "False", "One CNOT per layer"),
                                     (1, "True", "Shortened by Qiskit's compiler")):
        for level, color in zip(levels, BLUES):
            cells = [data[shortened, level, str(d)] for d in depths]
            clean = [data[shortened, "0.0", str(d)]["signal"].mean() for d in depths]
            signal = [c["signal"].mean() / s * 100 for c, s in zip(cells, clean)]
            accuracy = [c["test_accuracy"].mean() * 100 for c in cells]
            changed = [c["changed_predictions"].mean() * 100 for c in cells]
            axes[0, column].plot(depths, signal, "o-", color=color, label=f"{float(level) * 100:g}%")
            axes[1, column].plot(depths, accuracy, "o-", color=color)
            for what, values in (("signal", signal), ("accuracy", accuracy), ("changed", changed)):
                print(f"noise shortened={shortened} {level} {what} %:",
                      dict(zip(depths, np.round(values, 1).tolist())))
        axes[0, column].set_title(title, loc="left")
        axes[1, column].set_xlabel("Circuit layers")
        axes[1, column].set_xticks(depths)
    axes[0, 0].set_ylabel("Signal left (% of noise-free)")
    axes[0, 0].set_ylim(0, 108)
    axes[1, 0].set_ylabel("Test accuracy (%)")
    axes[0, 1].legend(title="Two-qubit\ngate error", loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    save(fig, "noise")


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    plot_boundaries()
    plot_compare()
    plot_depth()
    plot_noise()
