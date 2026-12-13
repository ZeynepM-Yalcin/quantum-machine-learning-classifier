"""Run the experiments and save every individual result as CSV in results/.

    python experiments/run.py            # everything
    python experiments/run.py compare    # or one of: compare, depth, noise
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # we parallelise over processes instead

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from qvc.classical import classical_models
from qvc.data import DATASETS, load_dataset
from qvc.noise import noisy_device
from qvc.quantum import QuantumClassifier

RESULTS = Path(__file__).parents[1] / "results"
SEEDS = range(10)
DEPTHS = (1, 2, 3, 4, 6, 8)
NOISE_SEEDS = range(5)
NOISE_LEVELS = (0.0, 0.003, 0.01, 0.03, 0.1)
SHOTS = 1000


def compare(job):
    """All models on the same split. The quantum depth (3) was fixed before looking at results."""
    dataset, seed = job
    X_train, X_test, y_train, y_test = load_dataset(dataset, seed)
    models = {
        "Quantum": QuantumClassifier(seed=seed),
        "Quantum, no entanglement": QuantumClassifier(entangle=False, seed=seed),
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


def depth(job):
    """Accuracy of the quantum classifier as the circuit gets deeper, without noise."""
    dataset, seed, n_layers = job
    X_train, X_test, y_train, y_test = load_dataset(dataset, seed)
    model = QuantumClassifier(n_layers=n_layers, seed=seed).fit(X_train, y_train)
    return [{
        "dataset": dataset, "seed": seed, "layers": n_layers,
        "train_accuracy": model.score(X_train, y_train),
        "test_accuracy": model.score(X_test, y_test),
    }]


def noise(job):
    """Train without noise, then run the trained circuit on noisy simulated hardware."""
    seed, n_layers, shorten = job
    X_train, X_test, y_train, y_test = load_dataset("moons", seed)
    model = QuantumClassifier(n_layers=n_layers, seed=seed).fit(X_train, y_train)
    ideal = model.predict(X_test)
    rows = []
    for level in NOISE_LEVELS:
        z = model.expectations(X_test, noisy_device(level, seed, shorten), SHOTS)
        predicted = model.classes_[(z @ model.readout_ + model.bias_ > 0).astype(int)]
        rows.append({
            "seed": seed, "layers": n_layers, "shortened": shorten, "two_qubit_error": level,
            "test_accuracy": np.mean(predicted == y_test),
            "ideal_accuracy": np.mean(ideal == y_test),
            "changed_predictions": np.mean(predicted != ideal),
            "signal": np.mean(np.abs(z)),
        })
    return rows


EXPERIMENTS = {
    "compare": (compare, list(product(DATASETS, SEEDS))),
    "depth": (depth, list(product(DATASETS, SEEDS, DEPTHS))),
    "noise": (noise, list(product(NOISE_SEEDS, DEPTHS, (False, True)))),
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
