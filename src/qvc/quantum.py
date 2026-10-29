"""A two-qubit PennyLane circuit with trainable layers and optional entanglement."""

import pennylane as qml

N_QUBITS = 2


def circuit(weights, x, entangle=True):
    """Repeat: load the data as rotations, apply trainable rotations, entangle the qubits.

    Loading the data again in every layer ("data re-uploading") is what lets a deeper
    circuit draw a more complicated decision boundary. The entangle flag lets us turn
    the CNOT off, so we can test later whether the entanglement actually matters.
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
