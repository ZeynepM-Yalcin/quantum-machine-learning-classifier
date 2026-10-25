"""A two-qubit PennyLane circuit that encodes a point with two features."""

import pennylane as qml

N_QUBITS = 2


def circuit(x):
    """Load the two features as rotation angles on both qubits, then measure.

    Each qubit sees both features, so later we can add trainable rotations between
    the encodings without losing information.
    """
    for wire in range(N_QUBITS):
        qml.RY(x[..., 0], wires=wire)
        qml.RZ(x[..., 1], wires=wire)
    return [qml.expval(qml.PauliZ(wire)) for wire in range(N_QUBITS)]
