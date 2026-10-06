"""Toy datasets with two features and two classes, so every model can be drawn."""

import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

DATASETS = ("blobs", "moons", "circles")


def load_dataset(name, seed, n_train=100, n_test=200):
    """Return X_train, X_test, y_train, y_test with features scaled to angles.

    The features become rotation angles in the quantum circuit, so they are scaled to
    [-pi/2, pi/2]. The scaler only sees the training data, so nothing leaks from the test set.
    """
    n = n_train + n_test
    if name == "blobs":
        X, y = make_blobs(n, centers=[[-1, -1], [1, 1]], cluster_std=0.9, random_state=seed)
    elif name == "moons":
        X, y = make_moons(n, noise=0.2, random_state=seed)
    elif name == "circles":
        X, y = make_circles(n, noise=0.12, factor=0.5, random_state=seed)
    else:
        raise ValueError(f"Unknown dataset {name!r}. Choose one of {DATASETS}.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=n_train, stratify=y, random_state=seed
    )
    scaler = MinMaxScaler((-np.pi / 2, np.pi / 2)).fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test
