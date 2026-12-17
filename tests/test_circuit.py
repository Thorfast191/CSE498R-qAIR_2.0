"""Tests for the circuit gates (CLAUDE.md section 6, item 2).

The central check: our Kronecker-product construction equals the same circuit built in
PennyLane (`default.qubit`, `qml.matrix`) to within 1e-5, with the same wire order and gate
conventions. PennyLane is a dev dependency; the test is skipped where it is missing.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from qair.layers.circuit import CircuitGate, circuit_unitary, cnot_chain_permutation, kron, ry, rz


def random_angles(n_layers: int, n_qubits: int, seed: int, scale: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n_layers, n_qubits, generator=g) * scale,
            torch.randn(n_layers, n_qubits, generator=g) * scale)


def pennylane_matrix(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """The same circuit in PennyLane: per layer RY, RZ on every wire, then the CNOT chain."""
    qml = pytest.importorskip("pennylane")
    n_layers, n_qubits = theta.shape

    def circuit() -> None:
        for layer in range(n_layers):
            for q in range(n_qubits):
                qml.RY(theta[layer, q], wires=q)
                qml.RZ(phi[layer, q], wires=q)
            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])

    return np.asarray(qml.matrix(circuit, wire_order=list(range(n_qubits)))())


@pytest.mark.parametrize("n_qubits,n_layers", [(1, 1), (2, 1), (2, 3), (3, 4), (4, 2), (6, 4)])
def test_circuit_equals_pennylane(n_qubits: int, n_layers: int) -> None:
    theta, phi = random_angles(n_layers, n_qubits, seed=n_qubits * 10 + n_layers)
    ours = circuit_unitary(theta, phi, cnot_chain_permutation(n_qubits)).numpy()
    reference = pennylane_matrix(theta.double().numpy(), phi.double().numpy())
    assert ours.shape == reference.shape == (2 ** n_qubits, 2 ** n_qubits)
    assert np.abs(ours - reference).max() < 1e-5


def test_single_qubit_gates_match_their_definitions() -> None:
    t = torch.tensor(0.7)
    c, s = np.cos(0.35), np.sin(0.35)
    np.testing.assert_allclose(ry(t).numpy(), [[c, -s], [s, c]], atol=1e-7)
    np.testing.assert_allclose(rz(t).numpy(), np.diag([np.exp(-0.35j), np.exp(0.35j)]), atol=1e-7)


def test_cnot_chain_permutation_equals_the_product_of_cnot_matrices() -> None:
    """C = CNOT(n-2,n-1) @ ... @ CNOT(0,1), each CNOT built as I kron CNOT kron I."""
    n = 4
    eye2 = torch.eye(2, dtype=torch.complex64)
    cnot = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.complex64)
    C = torch.eye(2 ** n, dtype=torch.complex64)
    for control in range(n - 1):
        parts = [eye2] * control + [cnot] + [eye2] * (n - control - 2)
        gate = parts[0]
        for part in parts[1:]:
            gate = kron(gate, part)
        C = gate @ C
    M = torch.randn(2 ** n, 2 ** n, dtype=torch.complex64)
    torch.testing.assert_close(M[cnot_chain_permutation(n), :], C @ M)


def test_zero_angles_give_the_cnot_chain_power() -> None:
    n, layers = 3, 2
    U = circuit_unitary(torch.zeros(layers, n), torch.zeros(layers, n), cnot_chain_permutation(n))
    perm = cnot_chain_permutation(n)
    C = torch.eye(2 ** n, dtype=torch.complex64)[perm, :]
    torch.testing.assert_close(U, C @ C)


def test_gate_is_unitary_for_any_angles_and_batched_over_heads() -> None:
    torch.manual_seed(0)
    gate = CircuitGate(n_heads=3, n_qubits=4, n_layers=4)
    with torch.no_grad():
        gate.angles.normal_(0, 3.0)
    U = gate.matrix()
    assert U.shape == (3, 16, 16) and U.dtype == torch.complex64
    eye = torch.eye(16, dtype=U.dtype).expand_as(U)
    assert (U @ U.conj().transpose(-1, -2) - eye).abs().max().item() < 1e-5
    for h in range(3):  # each head is its own circuit
        single = circuit_unitary(gate.angles[h, ..., 0], gate.angles[h, ..., 1], gate.inverse_perm)
        torch.testing.assert_close(U[h], single)


def test_gate_parameters_are_real_and_receive_gradients() -> None:
    gate = CircuitGate(n_heads=2, n_qubits=3, n_layers=2)
    assert not gate.angles.is_complex() and gate.angles.numel() == 2 * 2 * 3 * 2
    psi = torch.randn(2, 5, 2, 8, dtype=torch.complex64)
    gate(psi).abs().pow(2).sum().backward()          # norm is preserved: zero gradient expected
    assert gate.angles.grad is not None and gate.angles.grad.abs().max() < 1e-4
    gate.angles.grad = None
    gate(psi)[..., 0].abs().pow(2).sum().backward()  # a basis population: non-zero gradient
    assert gate.angles.grad.abs().max() > 1e-4


def test_circuit_gate_init_spread_deterministic_and_pennylane() -> None:
    torch.manual_seed(42)
    Uq, Uk, _ = CircuitGate(4, 4, 4), CircuitGate(4, 4, 4), CircuitGate(4, 4, 4)
    torch.manual_seed(42)
    Uq2 = CircuitGate(4, 4, 4)
    assert torch.equal(Uq.angles, Uq2.angles)
    assert Uq.angles.min() < -1.0 and Uq.angles.max() > 1.0 and Uq.angles.abs().max() <= math.pi
    eye = torch.eye(16, dtype=torch.complex64).expand(4, 16, 16)
    assert (Uk.matrix().conj().transpose(-1, -2) @ Uq.matrix() - eye).abs().max() > 0.5
    ours = Uq.matrix()[0].detach().numpy()
    reference = pennylane_matrix(Uq.angles[0, ..., 0].detach().double().numpy(),
                                 Uq.angles[0, ..., 1].detach().double().numpy())
    assert np.abs(ours - reference).max() < 1e-5
