"""Parameterised circuit unitaries for the circuit-gate model (CLAUDE.md section 6, item 2).

Everything here is an exact *classical* simulation: a head of size d_head = 2**n is read
as n "qubits", and each gate is an explicit 2**n x 2**n complex matrix built from
Kronecker products in PyTorch. Nothing runs on quantum hardware.

The circuit, per layer (L layers):
    RY(theta) then RZ(phi) on every qubit, then the CNOT chain
    CNOT(0,1), CNOT(1,2), ..., CNOT(n-2, n-1).
So one layer is  C @ (G_0 kron G_1 kron ... kron G_{n-1})  with  G_q = RZ(phi_q) @ RY(theta_q),
and the whole circuit is  U = layer_{L-1} @ ... @ layer_0.

Conventions match PennyLane's (`qml.matrix` with wire_order 0..n-1), which
`tests/test_circuit.py` checks to 1e-5: qubit 0 is the most significant bit of the basis
index, RY(t) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]] and
RZ(p) = diag(exp(-i p/2), exp(i p/2)).
"""
from __future__ import annotations

import math

import torch
from torch import nn


def ry(theta: torch.Tensor) -> torch.Tensor:
    """RY(theta) as (..., 2, 2) complex matrices."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64)


def rz(phi: torch.Tensor) -> torch.Tensor:
    """RZ(phi) = diag(e^{-i phi/2}, e^{i phi/2}) as (..., 2, 2) complex matrices."""
    one = torch.ones_like(phi)
    return torch.diag_embed(torch.stack([torch.polar(one, -phi / 2), torch.polar(one, phi / 2)], -1))


def kron(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched Kronecker product: (..., m, m) and (..., k, k) -> (..., m*k, m*k)."""
    m, k = a.shape[-1], b.shape[-1]
    out = a[..., :, None, :, None] * b[..., None, :, None, :]
    return out.reshape(*out.shape[:-4], m * k, m * k)


def cnot_chain_permutation(n_qubits: int) -> torch.Tensor:
    """Index map of the CNOT chain: row `y` of (C @ M) is row `inverse[y]` of M.

    The chain maps basis state |x> to |f(x)>, applying CNOT(0,1), then CNOT(1,2), ...
    in order (each target bit is XORed with the already-updated control bit). Returns
    f's inverse, so that `M[..., inverse, :]` equals `C @ M` without building C.
    """
    dim = 2 ** n_qubits
    forward = torch.empty(dim, dtype=torch.long)
    for x in range(dim):
        bits = [(x >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]  # qubit 0 = most significant
        for control in range(n_qubits - 1):
            bits[control + 1] ^= bits[control]
        forward[x] = sum(bit << (n_qubits - 1 - q) for q, bit in enumerate(bits))
    inverse = torch.empty_like(forward)
    inverse[forward] = torch.arange(dim)
    return inverse


def circuit_unitary(theta: torch.Tensor, phi: torch.Tensor, inverse_perm: torch.Tensor) -> torch.Tensor:
    """The circuit's unitary U.

    Args:
        theta, phi: RY and RZ angles of shape (..., L, n) (any leading batch dims, e.g. heads).
        inverse_perm: `cnot_chain_permutation(n)`.

    Returns:
        (..., 2**n, 2**n) complex64 unitaries.
    """
    gates = rz(phi) @ ry(theta)                           # (..., L, n, 2, 2): RY first, then RZ
    n_layers, n_qubits = theta.shape[-2], theta.shape[-1]
    U = None
    for layer in range(n_layers):
        local = gates[..., layer, 0, :, :]
        for q in range(1, n_qubits):
            local = kron(local, gates[..., layer, q, :, :])
        layer_U = local[..., inverse_perm, :]             # CNOT chain after the local gates
        U = layer_U if U is None else layer_U @ U
    return U


class CircuitGate(nn.Module):
    """[2] A learned circuit unitary per head (exact classical simulation).

    Parameters: RY and RZ angles for every head, layer and qubit, stored as one real
    tensor `angles` of shape (n_heads, L, n, 2) (2 * L * n real parameters per head).
    By default (`init_std=None`), angles are drawn independently from Uniform[-pi, pi]
    so U_q, U_k, U_v start spread across the unitary group instead of locking U_k^H U_q ~ I
    at step 0 under the shared encoder (and avoiding kinematic trapping at low lr).
    Passing an explicit `init_std` uses Normal(0, init_std) around C^L for diagnostics.
    """

    def __init__(self, n_heads: int, n_qubits: int, n_layers: int, init_std: float | None = None) -> None:
        super().__init__()
        self.n_qubits, self.n_layers = n_qubits, n_layers
        if init_std is None:
            angles = torch.empty(n_heads, n_layers, n_qubits, 2).uniform_(-math.pi, math.pi)
        else:
            angles = torch.randn(n_heads, n_layers, n_qubits, 2) * init_std
        self.angles = nn.Parameter(angles)
        self.register_buffer("inverse_perm", cnot_chain_permutation(n_qubits), persistent=False)

    def matrix(self) -> torch.Tensor:
        """(n_heads, 2**n, 2**n) complex64; computed once per forward pass."""
        angles = self.angles.float()
        return circuit_unitary(angles[..., 0], angles[..., 1], self.inverse_perm)

    def forward(self, psi: torch.Tensor) -> torch.Tensor:  # psi: (B, T, H, d_head) complex
        return torch.einsum("hij,bthj->bthi", self.matrix(), psi)
