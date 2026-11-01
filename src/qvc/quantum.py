"""A two-qubit variational classifier with a scikit-learn predict interface."""

import numpy as np
import pennylane as qml
from sklearn.base import BaseEstimator, ClassifierMixin

N_QUBITS = 2


def circuit(weights, x, entangle=True):
    """Repeat: load the data as rotations, apply trainable rotations, entangle the qubits.

    Loading the data again in every layer ("data re-uploading") is what lets a deeper
    circuit draw a more complicated decision boundary.
    """
    for layer in weights:
        for wire in range(N_QUBITS):
            # Both qubits see both features, so the version without entanglement
            # still has access to all of the data.
            qml.RY(x[..., 0], wires=wire)
            qml.RZ(x[..., 1], wires=wire)
            qml.Rot(*layer[wire], wires=wire)
        if entangle:
            qml.CNOT(wires=[0, 1])
    return [qml.expval(qml.PauliZ(wire)) for wire in range(N_QUBITS)]


class QuantumClassifier(ClassifierMixin, BaseEstimator):
    """Wraps the circuit as a scikit-learn classifier. Training is added next."""

    def __init__(self, n_layers=3, entangle=True, seed=0):
        self.n_layers = n_layers
        self.entangle = entangle
        self.seed = seed

    def expectations(self, X):
        """Measure <Z> on each qubit. Expects weights_ to be set first."""
        node = qml.QNode(circuit, qml.device("default.qubit", wires=N_QUBITS))
        return np.stack(node(self.weights_, np.asarray(X), entangle=self.entangle), axis=1)

    def decision_function(self, X):
        return self.expectations(X) @ self.readout_ + self.bias_

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)

    @property
    def n_parameters(self):
        return self.n_layers * N_QUBITS * 3 + N_QUBITS + 1
