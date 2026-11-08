import numpy as np
import pytest

from qvc.data import DATASETS, load_dataset


@pytest.mark.parametrize("name", DATASETS)
def test_dataset_sizes_and_scaling(name):
    X_train, X_test, y_train, y_test = load_dataset(name, seed=0)
    assert X_train.shape == (100, 2) and X_test.shape == (200, 2)
    assert np.allclose(X_train.min(axis=0), -np.pi / 2)
    assert np.allclose(X_train.max(axis=0), np.pi / 2)
    assert y_train.mean() == y_test.mean() == 0.5


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("spirals", seed=0)
