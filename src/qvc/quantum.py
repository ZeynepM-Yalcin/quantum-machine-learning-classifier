"""A two-qubit variational classifier with the same fit/predict interface as scikit-learn."""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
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
    """Trained on an exact simulator with the Adam optimizer and logistic loss."""

    def __init__(self, n_layers=3, entangle=True, steps=150, learning_rate=0.1, seed=0):
        self.n_layers = n_layers
        self.entangle = entangle
        self.steps = steps
        self.learning_rate = learning_rate
        self.seed = seed

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("QuantumClassifier needs exactly two classes.")
        signs = np.where(y == self.classes_[1], 1.0, -1.0)
        X = pnp.array(X, requires_grad=False)

        node = qml.QNode(circuit, qml.device("default.qubit", wires=N_QUBITS), diff_method="backprop")

        def loss(weights, readout, bias):
            z = node(weights, X, entangle=self.entangle)
            score = readout[0] * z[0] + readout[1] * z[1] + bias
            return pnp.mean(pnp.logaddexp(0.0, -signs * score))

        rng = np.random.default_rng(self.seed)
        weights = pnp.array(
            rng.uniform(-np.pi, np.pi, (self.n_layers, N_QUBITS, 3)), requires_grad=True
        )
        readout = pnp.array(np.ones(N_QUBITS), requires_grad=True)
        bias = pnp.array(0.0, requires_grad=True)

        optimizer = qml.AdamOptimizer(self.learning_rate)
        self.loss_curve_ = []
        for _ in range(self.steps):
            (weights, readout, bias), value = optimizer.step_and_cost(loss, weights, readout, bias)
            self.loss_curve_.append(float(value))

        self.weights_ = np.array(weights)
        self.readout_ = np.array(readout)
        self.bias_ = float(bias)
        return self

    def expectations(self, X, device=None, shots=None):
        """Measure <Z> on each qubit. Pass a noisy device to see what hardware would do."""
        node = qml.QNode(circuit, device or qml.device("default.qubit", wires=N_QUBITS))
        if shots is not None:
            node = qml.set_shots(node, shots=shots)
        return np.stack(node(self.weights_, np.asarray(X), entangle=self.entangle), axis=1)

    def decision_function(self, X, device=None, shots=None):
        return self.expectations(X, device, shots) @ self.readout_ + self.bias_

    def predict(self, X, device=None, shots=None):
        return self.classes_[(self.decision_function(X, device, shots) > 0).astype(int)]

    @property
    def n_parameters(self):
        return self.n_layers * N_QUBITS * 3 + N_QUBITS + 1
