"""Mechanism tests for interference attention (CLAUDE.md section 6, Phase 3a).

Each mechanism the thesis relies on is checked directly: Born normalisation with
sharpness, destructive interference (and its absence in the decoherent control A8), the
Pauli readout against explicitly built Pauli operators, A1's real coefficients, A7's
straight-through collapse, coefficient dropout and the fp32 guard. Tiny sizes, CPU only.
"""
from __future__ import annotations

import math

import pytest
import torch

from qair.layers.collapse import collapse_top1
from qair.layers.quantum_block import (SHARP_EPS, InterferenceAttention, coherent_mix, incoherent_populations,
                                       pauli_z_strings)

D, H, B, T = 32, 2, 2, 7            # d_head 16 = 4 "qubits"
Q1 = dict(gate_type="circuit", readout="pauli")
VARIANTS: dict[str, dict] = {
    "Q1-circuit": Q1,
    "Q1-dense": dict(gate_type="dense", readout="pauli"),
    "A1": dict(Q1, coeff_phase=False),
    "A8": dict(Q1, mixing="incoherent"),
    "A7": dict(Q1, early_collapse=True),
    "pauli_order=full": dict(Q1, pauli_order="full"),
    "A3": dict(Q1, norm="softmax"),
    "reim": dict(gate_type="circuit", readout="reim"),
}


def attention(seed: int = 0, **kw) -> InterferenceAttention:
    torch.manual_seed(seed)
    return InterferenceAttention(D, H, **kw)


def x_input(seed: int = 1, t: int = T) -> torch.Tensor:
    return torch.randn(B, t, D, generator=torch.Generator().manual_seed(seed))


def overlaps(attn: InterferenceAttention, x: torch.Tensor) -> torch.Tensor:
    psi = attn.encode(x)
    q, k = (g(psi).transpose(1, 2) for g in (attn.Uq, attn.Uk))
    return q @ k.conj().transpose(-1, -2)


def causal(t: int) -> torch.Tensor:
    return torch.ones(t, t, dtype=torch.bool).tril()


# ---------------------------------------------------------------- Born normalisation and sharpness
@pytest.mark.parametrize("log_beta", [-1.0, 0.0, 1.0, 3.0])
def test_born_normalisation_holds_for_any_sharpness(log_beta: float) -> None:
    attn = attention(**Q1)
    with torch.no_grad():
        attn.log_sharpness.fill_(log_beta)
    c, log_p = attn.coefficients(overlaps(attn, x_input()), causal(T))
    torch.testing.assert_close((c.abs() ** 2).sum(-1), torch.ones(B, H, T), atol=1e-4, rtol=0)
    assert (c[..., ~causal(T)] == 0).all()                         # nothing from the future
    assert torch.isfinite(log_p.exp()).all()


def test_sharpness_one_is_the_plain_born_rule() -> None:
    """beta = 1: c_ij = a_ij / sqrt(sum_j |a_ij|^2) (up to eps), the Phase 0 rule."""
    attn = attention(**Q1)
    a = overlaps(attn, x_input())
    a = torch.where(a.abs() < 0.05, a + 0.1 * torch.where(a.real >= 0, 1.0, -1.0), a).masked_fill(~causal(T), 0)
    assert (a.abs()[..., causal(T)] ** 2).min() > 1e3 * SHARP_EPS    # eps is negligible here
    c, _ = attn.coefficients(a, causal(T))
    plain = a / (a.abs() ** 2).sum(-1, keepdim=True).sqrt()
    torch.testing.assert_close(c, plain, atol=1e-4, rtol=0)


def test_larger_beta_gives_sharper_weights() -> None:
    attn = attention(**Q1)
    a = overlaps(attn, x_input())
    entropies = []
    for log_beta in (-1.0, 0.0, 1.0, 2.0):
        with torch.no_grad():
            attn.log_sharpness.fill_(log_beta)
        _, log_p = attn.coefficients(a, causal(T))
        p = log_p.exp()
        entropies.append(float(-(p * log_p.clamp_min(-1e4)).sum(-1)[..., 1:].mean().detach()))
    assert entropies == sorted(entropies, reverse=True) and entropies[0] > entropies[-1] + 0.1


def test_very_large_beta_does_not_underflow() -> None:
    """|a|^(2 beta) underflows fp32 for beta ~ 20 and small overlaps; the log-space
    computation must still give normalised, finite coefficients and gradients."""
    attn = attention(**Q1)
    with torch.no_grad():
        attn.log_sharpness.fill_(math.log(20.0))
    a = overlaps(attn, x_input()) * 0.05                       # every |a| small
    c, _ = attn.coefficients(a, causal(T))
    torch.testing.assert_close((c.abs() ** 2).sum(-1), torch.ones(B, H, T), atol=1e-4, rtol=0)


# ---------------------------------------------------------------- interference (Q1) vs mixture (A8)
def test_opposite_phases_cancel_in_superposition_but_not_in_a_mixture() -> None:
    """Two keys with equal weight whose values are the same state with opposite phase:
    the superposition cancels to zero norm, the classical mixture keeps norm 1."""
    c = torch.tensor([[[[1.0, 0.0], [2 ** -0.5, 2 ** -0.5]]]], dtype=torch.complex64)  # (1,1,2,2)
    state = torch.zeros(4, dtype=torch.complex64)
    state[0] = 1.0
    for sign, coherent_norm in ((-1.0, 0.0), (1.0, 2.0)):
        v = torch.stack([state, sign * state])[None, None]            # (1,1,2,4)
        populations = coherent_mix(c, v).abs() ** 2
        assert populations[0, 0, 1].sum().item() == pytest.approx(coherent_norm, abs=1e-6)
        mixture = incoherent_populations(c, v)
        assert mixture[0, 0, 1].sum().item() == pytest.approx(1.0, abs=1e-6)   # no interference
        torch.testing.assert_close(mixture[0, 0, 1], torch.tensor([1.0, 0, 0, 0]))


def test_mixture_is_exactly_the_diagonal_of_the_coherent_double_sum() -> None:
    """|sum_j c_j v_jx|^2 = sum_j |c_j|^2 |v_jx|^2 + cross terms; A8 keeps the first part."""
    g = torch.Generator().manual_seed(0)
    c = torch.randn(1, 1, 3, 3, dtype=torch.complex64, generator=g)
    v = torch.randn(1, 1, 3, 8, dtype=torch.complex64, generator=g)
    double_sum = torch.einsum("ij,ik,jx,kx->ix", c[0, 0].conj(), c[0, 0], v[0, 0].conj(), v[0, 0])
    diagonal = torch.einsum("ij,jx->ix", c[0, 0].abs() ** 2, v[0, 0].abs() ** 2)
    torch.testing.assert_close(double_sum.real, (coherent_mix(c, v).abs() ** 2)[0, 0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(incoherent_populations(c, v)[0, 0], diagonal)
    assert (double_sum.real - diagonal).abs().max() > 1e-2          # cross terms are not negligible


def test_a8_has_exactly_the_parameters_of_q1_and_agrees_with_it_on_one_key() -> None:
    q1, a8 = attention(**Q1), attention(**VARIANTS["A8"])
    assert {k: v.shape for k, v in q1.state_dict().items()} == {k: v.shape for k, v in a8.state_dict().items()}
    x = x_input(t=1)                                                # one key: no cross terms exist
    torch.testing.assert_close(q1(x), a8(x))
    assert not torch.allclose(q1(x_input()), a8(x_input()))        # with several keys they differ


def test_a1_coefficients_are_the_magnitudes_of_q1s() -> None:
    q1, a1 = attention(**Q1), attention(**VARIANTS["A1"])
    a = overlaps(q1, x_input())
    c_q1, _ = q1.coefficients(a, causal(T))
    c_a1, _ = a1.coefficients(a, causal(T))
    assert not c_a1.is_complex() and (c_a1 >= 0).all()
    torch.testing.assert_close(c_a1, c_q1.abs(), atol=1e-3, rtol=0)  # equal up to the eps in |a|


# ---------------------------------------------------------------- Pauli readout
def pauli_z(n: int, qubits: tuple[int, ...]) -> torch.Tensor:
    """Z on `qubits`, identity elsewhere, as an explicit 2^n x 2^n matrix (qubit 0 first)."""
    z, eye = torch.diag(torch.tensor([1.0, -1.0])), torch.eye(2)
    out = torch.ones(1, 1)
    for q in range(n):
        out = torch.kron(out, z if q in qubits else eye)
    return out


def test_pauli_features_equal_explicit_expectation_values() -> None:
    n = 4
    psi = torch.randn(5, 2 ** n, dtype=torch.complex64, generator=torch.Generator().manual_seed(0))
    features = (psi.abs() ** 2) @ pauli_z_strings(n)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    observables = [(i,) for i in range(n)] + pairs + [()]
    for col, qubits in enumerate(observables):
        O = pauli_z(n, qubits).to(torch.complex64)
        expectation = torch.einsum("bi,ij,bj->b", psi.conj(), O, psi).real   # <psi|O|psi>, unnormalised
        torch.testing.assert_close(features[:, col], expectation, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(features[:, -1], (psi.abs() ** 2).sum(-1))   # ||psi||^2 kept


def test_pauli_feature_counts() -> None:
    assert pauli_z_strings(6).shape == (64, 6 + 15 + 1)                      # 22 at d_head = 64
    full = pauli_z_strings(4, "full")
    assert full.shape == (16, 16)
    torch.testing.assert_close(full.T @ full, 16 * torch.eye(16))            # all Z-strings: invertible
    with pytest.raises(ValueError):
        pauli_z_strings(4, 3)


def test_measurement_width_follows_the_readout() -> None:
    assert attention(**Q1).measure.in_features == H * (4 + 6 + 1)
    assert attention(**VARIANTS["pauli_order=full"]).measure.in_features == H * 16
    assert attention(**VARIANTS["reim"]).measure.in_features == 2 * D


# ---------------------------------------------------------------- early collapse (A7)
def test_collapse_keeps_the_largest_component_with_its_phase_and_unit_norm() -> None:
    state = torch.tensor([[0.1 + 0.1j, -0.6 + 0.8j, 0.3 + 0.0j]], dtype=torch.complex64)
    out = collapse_top1(state)
    torch.testing.assert_close(out, torch.tensor([[0, -0.6 + 0.8j, 0]], dtype=torch.complex64))
    real = collapse_top1(torch.tensor([0.2, -0.9, 0.5]))                     # A7c: sign kept
    torch.testing.assert_close(real, torch.tensor([0.0, -1.0, 0.0]))


def test_collapse_passes_gradients_straight_through() -> None:
    state = torch.randn(3, 8, dtype=torch.complex64, requires_grad=True)
    weights = torch.randn(3, 8, dtype=torch.complex64)
    (collapse_top1(state) * weights).real.sum().backward()
    torch.testing.assert_close(state.grad, weights.conj())   # d Re(w z)/dz* convention: identity map


def test_a7_reads_out_one_basis_state_per_head() -> None:
    attn = attention(**VARIANTS["A7"])
    attn.record_stats = True
    attn(x_input())
    torch.testing.assert_close(attn.last_stats["norm2"], torch.ones(H))       # renormalised to 1


# ---------------------------------------------------------------- every variant
@pytest.mark.parametrize("name", VARIANTS)
def test_variants_are_causal(name: str) -> None:
    attn = attention(**VARIANTS[name]).eval()
    x = x_input()
    x2 = x.clone()
    x2[:, 4:] += 1.0
    with torch.no_grad():
        a, b = attn(x), attn(x2)
    torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-5, rtol=0)
    assert not torch.allclose(a[:, 4:], b[:, 4:])


@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("log_beta", [-2.0, 0.0, 3.0])
def test_gradients_are_finite_even_at_extreme_sharpness(name: str, log_beta: float) -> None:
    attn = attention(**VARIANTS[name], dropout=0.1)
    with torch.no_grad():
        attn.log_sharpness.fill_(log_beta)
    for x in (x_input(), torch.zeros(B, T, D), x_input(t=1)):       # random, degenerate, one position
        attn.zero_grad()
        out = attn(x)
        assert torch.isfinite(out).all()
        out.pow(2).sum().backward()
        for pname, p in attn.named_parameters():
            assert p.grad is None or torch.isfinite(p.grad).all(), (name, pname)


@pytest.mark.parametrize("name", VARIANTS)
def test_no_complex_parameters(name: str) -> None:
    assert not any(p.is_complex() for p in attention(**VARIANTS[name]).parameters())


def test_complex_ops_stay_fp32_under_autocast() -> None:
    attn = attention(**Q1).eval()
    x = x_input()
    with torch.no_grad():
        plain = attn(x)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            autocast = attn(x.to(torch.bfloat16))
    assert autocast.dtype == torch.float32
    torch.testing.assert_close(autocast, plain, atol=2e-2, rtol=0)   # input rounded to bf16 only


def test_dropout_acts_on_the_coefficients_in_training_only() -> None:
    attn = attention(**Q1, dropout=0.5)
    x = x_input()
    attn.eval()
    with torch.no_grad():
        first, second = attn(x), attn(x)
    torch.testing.assert_close(first, second)                       # deterministic in eval
    attn.train()
    with torch.no_grad():
        noisy = attn(x)
    assert not torch.allclose(noisy, first)
    no_drop = attention(**Q1)
    with torch.no_grad():
        torch.testing.assert_close(no_drop.train()(x), no_drop.eval()(x))


@pytest.mark.parametrize("kw,message", [
    (dict(gate_type="circuit", use_unitary=False), "dense gates"),
    (dict(Q1, mixing="incoherent", readout="reim"), "incoherent"),
    (dict(Q1, mixing="incoherent", early_collapse=True), "incoherent"),
    (dict(Q1, coeff_phase=False, norm="softmax"), "coeff_phase"),
    (dict(Q1, gate_type="unitary"), "gate_type"),
])
def test_invalid_combinations_raise(kw: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        InterferenceAttention(D, H, **kw)


def test_stats_report_beta_entropy_and_norm() -> None:
    attn = attention(**Q1)
    attn.record_stats = True
    attn(x_input())
    stats = attn.last_stats
    torch.testing.assert_close(stats["beta"], torch.ones(H))
    assert ((stats["entropy_frac"] > 0) & (stats["entropy_frac"] <= 1 + 1e-5)).all()
    assert (stats["norm2"] > 0).all()


# ---------------------------------------------------------------- encodings (amendment A-1)
def test_linear_encoding_gives_unit_states_with_the_polar_parameter_count() -> None:
    linear, polar = attention(**Q1, encoding="linear"), attention(**Q1, encoding="polar")
    assert sum(p.numel() for p in linear.parameters()) == sum(p.numel() for p in polar.parameters())
    psi = linear.encode(x_input())
    torch.testing.assert_close((psi.abs() ** 2).sum(-1), torch.ones(B, T, H), atol=1e-5, rtol=0)
    assert psi.imag.abs().max() > 0
    real = attention(**Q1, encoding="linear", use_phase=False).encode(x_input())
    assert real.imag.abs().max() == 0


def test_linear_encoding_works_with_every_variant() -> None:
    for name, kw in VARIANTS.items():
        attn = attention(**{**kw, "encoding": "linear"})
        out = attn(x_input())
        assert torch.isfinite(out).all(), name
        out.pow(2).sum().backward()


def test_unknown_encoding_raises() -> None:
    with pytest.raises(ValueError, match="encoding"):
        InterferenceAttention(D, H, **Q1, encoding="sphere")


def test_amplitude_dropout_preserves_born_norm_in_training_and_noop_in_eval() -> None:
    a8 = attention(seed=0, **VARIANTS["A8"], encoding="linear", dropout=0.1).train()
    a8.record_stats = True
    x = torch.randn(128, 16, D, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        a8(x)
        assert a8.last_stats["norm2"].mean().item() == pytest.approx(1.0, abs=0.03)
        a8.eval()
        a8(x)
        torch.testing.assert_close(a8.last_stats["norm2"], torch.ones(H), atol=1e-5, rtol=0)

    q1_drop = attention(seed=0, **Q1, encoding="linear", dropout=0.1).eval()
    q1_clean = attention(seed=0, **Q1, encoding="linear", dropout=0.0).eval()
    q1_drop.load_state_dict(q1_clean.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(q1_drop(x[:2]), q1_clean(x[:2]))


def test_a3_softmax_norm_finite_gradients_at_zero_overlap() -> None:
    attn = attention(**VARIANTS["A3"], encoding="linear")
    a = torch.zeros(1, H, 3, 3, dtype=torch.complex64, requires_grad=True)
    c, _ = attn.coefficients(a, causal(3))
    (c * torch.arange(1, 4, dtype=torch.float32)).sum().backward()
    assert torch.isfinite(c).all() and a.grad is not None and torch.isfinite(a.grad).all()
