"""Noisy simulated hardware, using Qiskit Aer through PennyLane's Qiskit plugin."""

import pennylane as qml
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from qvc.quantum import N_QUBITS

BASIS_GATES = ["rz", "sx", "x", "cx"]


def build_noise_model(two_qubit_error):
    """One knob for hardware quality: the error rate of the two-qubit gate.

    The other rates scale with it. Single-qubit gates are 10 times better and readout is
    2 times worse, roughly the proportions seen on superconducting chips. RZ is left
    error-free because hardware does it by changing the phase of later pulses.
    """
    model = NoiseModel(basis_gates=BASIS_GATES)
    if two_qubit_error > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(two_qubit_error / 10, 1), ["sx", "x"])
        model.add_all_qubit_quantum_error(depolarizing_error(two_qubit_error, 2), ["cx"])
        flip = min(2 * two_qubit_error, 0.5)
        model.add_all_qubit_readout_error(ReadoutError([[1 - flip, flip], [flip, 1 - flip]]))
    return model


def noisy_device(two_qubit_error, seed=0, shorten=True):
    """A noisy simulated chip.

    shorten=True lets Qiskit's compiler rewrite the circuit. Any two-qubit circuit can be
    rewritten with at most 3 CNOTs, so this caps the noise however many layers there are.
    shorten=False keeps one CNOT per layer, which is closer to what happens on circuits
    with more qubits, where no such shortcut exists.
    """
    return qml.device(
        "qiskit.aer",
        wires=N_QUBITS,
        noise_model=build_noise_model(two_qubit_error),
        seed_simulator=seed,
        optimization_level=2 if shorten else 1,
    )
