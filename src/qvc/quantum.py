"""A two-qubit PennyLane circuit with trainable per-layer rotations."""

import pennylane as qml

N_QUBITS = 2


def circuit(weights, x):
    """Repeat: load the data as rotations, then apply trainable rotations.

    Loading the data again in every layer ("data re-uploading") is what lets a deeper
    circuit draw a more complicated decision boundary.
    """
    for layer in weights:
        for wire in range(N_QUBITS):
            qml.RY(x[..., 0], wires=wire)
            qml.RZ(x[..., 1], wires=wire)
            qml.Rot(*layer[wire], wires=wire)
    return [qml.expval(qml.PauliZ(wire)) for wire in range(N_QUBITS)]
