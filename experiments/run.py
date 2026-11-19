"""Run the experiments and save every individual result as CSV in results/.

    python experiments/run.py            # everything
    python experiments/run.py compare    # or one of: compare
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # we parallelise over processes instead

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from qvc.classical import classical_models
from qvc.data import DATASETS, load_dataset
from qvc.quantum import QuantumClassifier

RESULTS = Path(__file__).parents[1] / "results"
SEEDS = range(10)


def compare(job):
    """All models on the same split. The quantum depth (3) was fixed before looking at results."""
    dataset, seed = job
    X_train, X_test, y_train, y_test = load_dataset(dataset, seed)
    models = {
        "Quantum": QuantumClassifier(seed=seed),
        **classical_models(seed),
    }
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        rows.append({
            "dataset": dataset, "seed": seed, "model": name,
            "train_accuracy": model.score(X_train, y_train),
            "test_accuracy": model.score(X_test, y_test),
        })
    return rows


EXPERIMENTS = {
    "compare": (compare, list(product(DATASETS, SEEDS))),
}


def main(names):
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        for name in names:
            function, jobs = EXPERIMENTS[name]
            rows = [row for result in pool.map(function, jobs) for row in result]
            with open(RESULTS / f"{name}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved results/{name}.csv ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or EXPERIMENTS)
