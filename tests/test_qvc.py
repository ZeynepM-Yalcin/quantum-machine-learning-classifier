import numpy as np
import pytest

from qvc.data import DATASETS, load_dataset
from qvc.noise import noisy_device
from qvc.quantum import QuantumClassifier


@pytest.fixture(scope="module")
def trained():
    X_train, X_test, y_train, y_test = load_dataset("moons", seed=0)
    model = QuantumClassifier(n_layers=2, steps=60).fit(X_train, y_train)
    return model, X_test, y_test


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


def test_training_learns_moons(trained):
    model, X_test, y_test = trained
    assert model.loss_curve_[-1] < model.loss_curve_[0] / 2
    assert model.score(X_test, y_test) > 0.8


def test_parameter_count(trained):
    model, _, _ = trained
    assert model.n_parameters == model.weights_.size + model.readout_.size + 1


def test_without_entanglement_a_qubit_ignores_the_other_qubits_weights():
    X = np.random.default_rng(0).uniform(-1, 1, (5, 2))
    weights = np.random.default_rng(1).uniform(-1, 1, (2, 2, 3))
    changed = weights.copy()
    changed[:, 1] += 0.7

    def first_qubit(w, entangle):
        model = QuantumClassifier(entangle=entangle)
        model.weights_ = w
        return model.expectations(X)[:, 0]

    assert np.allclose(first_qubit(weights, False), first_qubit(changed, False))
    assert not np.allclose(first_qubit(weights, True), first_qubit(changed, True))


def test_qiskit_without_noise_matches_pennylane(trained):
    """Catches qubit-order mistakes between the two libraries."""
    model, X_test, _ = trained
    X = X_test[:10]
    exact = model.expectations(X)
    sampled = model.expectations(X, noisy_device(0.0), shots=20_000)
    assert np.allclose(sampled, exact, atol=0.04)


def test_noise_weakens_the_signal(trained):
    model, X_test, _ = trained
    X = X_test[:10]
    signals = [
        np.abs(model.expectations(X, noisy_device(p), shots=5_000)).mean() for p in (0.0, 0.03, 0.1)
    ]
    assert signals[0] > signals[1] > signals[2]


def test_compiler_shortening_protects_deep_circuits():
    """Shortening caps the CNOT count, so more of the signal survives in a deep circuit."""
    model = QuantumClassifier()
    model.weights_ = np.random.default_rng(0).uniform(-np.pi, np.pi, (8, 2, 3))
    X = np.random.default_rng(1).uniform(-1.5, 1.5, (10, 2))
    kept = {
        shorten: np.abs(model.expectations(X, noisy_device(0.1, shorten=shorten), shots=5_000)).mean()
        for shorten in (True, False)
    }
    assert kept[True] > 1.3 * kept[False]
