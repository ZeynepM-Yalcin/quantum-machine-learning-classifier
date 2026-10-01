"""Toy datasets with two features and two classes, so every model can be drawn."""

from sklearn.datasets import make_blobs, make_moons

DATASETS = ("blobs", "moons")


def load_dataset(name, seed, n=300):
    if name == "blobs":
        return make_blobs(n, centers=[[-1, -1], [1, 1]], cluster_std=0.9, random_state=seed)
    if name == "moons":
        return make_moons(n, noise=0.2, random_state=seed)
