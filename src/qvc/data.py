"""Toy datasets with two features and two classes, so every model can be drawn."""

from sklearn.datasets import make_blobs, make_circles, make_moons

DATASETS = ("blobs", "moons", "circles")


def load_dataset(name, seed, n=300):
    if name == "blobs":
        return make_blobs(n, centers=[[-1, -1], [1, 1]], cluster_std=0.9, random_state=seed)
    if name == "moons":
        return make_moons(n, noise=0.2, random_state=seed)
    if name == "circles":
        return make_circles(n, noise=0.12, factor=0.5, random_state=seed)
    raise ValueError(f"Unknown dataset {name!r}. Choose one of {DATASETS}.")
