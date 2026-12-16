"""Tests for the interference-attention block (the former `__main__` checks, plus more).

All models are tiny (d_model=32, 2 layers) so the file runs on CPU in about a second.
"""
from __future__ import annotations

import pytest
import torch

from qair.layers.quantum_block import QuantumEncoding, QuantumGPT, RotationGate
from qair.utils.params import count_real_params, relative_gap

V, B, T = 50, 2, 12
TINY = dict(d_model=32, n_heads=4, n_layers=2, max_len=T)
ABLATIONS: dict[str, dict] = {
    "full": {},
    "use_phase=False": {"use_phase": False},
    "use_unitary=False": {"use_unitary": False},
    "norm=softmax": {"norm": "softmax"},
    "born_head=False": {"born_head": False},
}


def build(**kw) -> QuantumGPT:
    """A tiny QuantumGPT with fixed initial weights."""
    torch.manual_seed(0)
    return QuantumGPT(V, **TINY, **kw)


@pytest.fixture
def idx() -> torch.Tensor:
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(1))


# ---------------------------------------------------------------- forward / backward
@pytest.mark.parametrize("name", ABLATIONS)
def test_forward_backward_is_finite(name: str, idx: torch.Tensor) -> None:
    model = build(**ABLATIONS[name])
    logp, loss = model(idx, idx)
    assert logp.shape == (B, T, V)
    assert torch.isfinite(loss)
    loss.backward()
    for pname, p in model.named_parameters():
        assert p.grad is not None, f"no gradient for {pname}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {pname}"


@pytest.mark.parametrize("name", ABLATIONS)
def test_output_is_a_probability_distribution(name: str, idx: torch.Tensor) -> None:
    logp, _ = build(**ABLATIONS[name])(idx)
    torch.testing.assert_close(logp.exp().sum(-1), torch.ones(B, T), atol=1e-4, rtol=0)


# ---------------------------------------------------------------- quantum pieces
def test_encoding_is_unit_norm_per_head() -> None:
    torch.manual_seed(0)
    psi = QuantumEncoding(32, 4)(torch.randn(B, T, 32))
    assert psi.shape == (B, T, 4, 8) and psi.is_complex()
    torch.testing.assert_close(psi.abs().pow(2).sum(-1), torch.ones(B, T, 4))


@pytest.mark.parametrize("gate", ["Uq", "Uk", "Uv"])
def test_rotation_gates_are_unitary_at_init(gate: str) -> None:
    for block in build().blocks:
        U = getattr(block.attn, gate).matrix()
        eye = torch.eye(U.shape[-1], dtype=U.dtype).expand_as(U)
        assert (U @ U.conj().transpose(-1, -2) - eye).abs().max().item() < 1e-5


def test_rotation_gate_is_unitary_for_large_parameters() -> None:
    """Unitarity must hold for any parameters, not just near the identity at init."""
    torch.manual_seed(0)
    gate = RotationGate(n_heads=4, d_head=8)
    with torch.no_grad():
        gate.re.normal_(0, 0.5)
        gate.im.normal_(0, 0.5)
    U = gate.matrix()
    eye = torch.eye(8, dtype=U.dtype).expand_as(U)
    assert (U @ U.conj().transpose(-1, -2) - eye).abs().max().item() < 1e-4


def test_non_unitary_gate_is_identity_plus_generator() -> None:
    gate = RotationGate(n_heads=2, d_head=4, use_unitary=False)
    A = torch.complex(gate.re, gate.im)
    torch.testing.assert_close(gate.matrix(), torch.eye(4, dtype=A.dtype) + A)


def test_use_phase_false_does_not_remove_complex_coefficients() -> None:
    """Records review finding #2: a real encoding does NOT remove interference, because
    the complex rotation gates put phases back into q and k (hence A1 = Born(|a|))."""
    model = build(use_phase=False)
    attn = model.blocks[0].attn
    psi = attn.encode(torch.randn(B, T, TINY["d_model"]))
    assert psi.imag.abs().max().item() == 0.0  # the encoding itself is real...
    q, k = attn.Uq(psi), attn.Uk(psi)
    a = torch.einsum("bthd,bshd->bhts", q, k.conj())
    assert a.imag.abs().max().item() > 1e-4  # ...but the attention coefficients are not


# ---------------------------------------------------------------- causality
@pytest.mark.parametrize("name", ABLATIONS)
def test_causal_masking(name: str, idx: torch.Tensor) -> None:
    """Changing tokens from position t on must not change any output before t."""
    model = build(**ABLATIONS[name]).eval()
    t = T // 2
    idx2 = idx.clone()
    idx2[:, t:] = (idx2[:, t:] + 1) % V
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(idx2)
    torch.testing.assert_close(a[:, :t], b[:, :t], atol=1e-5, rtol=0)
    assert not torch.allclose(a[:, t:], b[:, t:])  # sanity: later outputs do change


# ---------------------------------------------------------------- parameter matching
@pytest.mark.parametrize("name", ["use_phase=False", "use_unitary=False", "norm=softmax"])
def test_flag_ablations_have_identical_parameter_counts(name: str) -> None:
    """These flags change behaviour only, never parameters (stronger than the ±1% rule)."""
    assert count_real_params(build(**ABLATIONS[name])) == count_real_params(build())


@pytest.mark.xfail(
    strict=True,
    reason="A4 superseded by decision D2 (CLAUDE.md §6, §7): every model has the softmax head; "
           "a Born-head variant's matching is designed only if it is run",
)
def test_born_head_ablation_is_parameter_matched() -> None:
    reference = count_real_params(build())
    assert relative_gap(count_real_params(build(born_head=False)), reference) <= 0.01
