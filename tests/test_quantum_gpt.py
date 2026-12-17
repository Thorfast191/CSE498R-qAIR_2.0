"""Tests for the quantum-inspired GPT (CLAUDE.md section 6): it is the softmax baseline's
skeleton with only the attention block and the head swapped, it behaves as a causal
language model with a Born-rule head, it runs under AMP, and its diagnostics use no RNG."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from qair.config import ModelConfig
from qair.layers.quantum_block import BornHead, InterferenceAttention
from qair.models.quantum_gpt import attention_stats, interference_layers
from qair.models.registry import build_model

VOCAB = 37


def tiny(**kw) -> ModelConfig:
    """Q1-circuit at d_head = 2**3 = 8 ("3 qubits"), d_model = 2 * 8 = 16."""
    return ModelConfig(**{"name": "quantum_gpt", "n_qubits": 3, "n_heads": 2, "n_layers": 2,
                          "max_len": 32, **kw})


@pytest.fixture
def model() -> torch.nn.Module:
    torch.manual_seed(0)
    return build_model(tiny(), VOCAB).eval()


@pytest.mark.parametrize("born_head", [False, True])
def test_outputs_are_log_probabilities(born_head: bool) -> None:
    """Default (decision D2): the baselines' softmax head; born_head=true: the Born head."""
    torch.manual_seed(0)
    model = build_model(tiny(born_head=born_head), VOCAB).eval()
    idx = torch.randint(0, VOCAB, (3, 10))
    logp, loss = model(idx)
    assert logp.shape == (3, 10, VOCAB) and loss is None
    torch.testing.assert_close(logp.exp().sum(-1), torch.ones(3, 10), atol=1e-5, rtol=0)
    assert isinstance(model.head, BornHead) == born_head


def test_causal_and_right_padding(model) -> None:
    idx = torch.randint(1, VOCAB, (1, 12))
    changed = idx.clone()
    changed[0, 7:] = (changed[0, 7:] + 1) % VOCAB
    a, _ = model(idx)
    b, _ = model(changed)
    torch.testing.assert_close(a[0, :7], b[0, :7], atol=1e-5, rtol=0)
    assert not torch.allclose(a[0, 7:], b[0, 7:])
    padded = torch.cat([idx, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    torch.testing.assert_close(model(padded)[0][:, :12], a, atol=1e-5, rtol=0)


def test_only_attention_and_head_differ_from_the_softmax_baseline() -> None:
    """The shared skeleton (embeddings, positions, LayerNorms, MLPs) is identical in names,
    shapes and initialisation; everything else lives in the attention blocks and the head."""
    torch.manual_seed(0)
    quantum = build_model(tiny(), VOCAB)
    torch.manual_seed(0)
    softmax = build_model(tiny(name="softmax_gpt"), VOCAB)
    def shared(m):
        return {k: v for k, v in m.state_dict().items() if ".attn." not in k and not k.startswith("head.")}
    q, s = shared(quantum), shared(softmax)
    assert q.keys() == s.keys() and all(q[k].shape == s[k].shape for k in q)
    for key in ("tok.weight", "pos.weight", "blocks.0.mlp.fc.weight"):    # same initialisation scheme
        assert q[key].std().item() == pytest.approx(s[key].std().item(), rel=0.15), key
    torch.testing.assert_close(q["blocks.1.mlp.proj.weight"].std(), s["blocks.1.mlp.proj.weight"].std(),
                               rtol=0.15, atol=0)                             # residual-scaled
    assert len(interference_layers(quantum)) == 2 and not interference_layers(softmax)


def test_measurement_gets_the_residual_initialisation() -> None:
    torch.manual_seed(0)
    model = build_model(ModelConfig(name="quantum_gpt", n_qubits=6, n_heads=4, n_layers=4), VOCAB)
    std = interference_layers(model)[0].measure.weight.std().item()
    assert std == pytest.approx(0.02 / (2 * 4) ** 0.5, rel=0.05)


@pytest.mark.parametrize("change", [dict(encoding="polar"), dict(gate_type="dense"), dict(coeff_phase=False), dict(mixing="incoherent"),
                                    dict(early_collapse=True), dict(pauli_order="full"), dict(readout="reim"),
                                    dict(norm="softmax")])
def test_every_flag_reaches_every_layer(change: dict) -> None:
    model = build_model(tiny(**change), VOCAB)
    attn = interference_layers(model)
    expected = {"encoding": "encoding", "gate_type": "gate_type", "coeff_phase": "coeff_phase", "mixing": "mixing",
                "early_collapse": "early_collapse", "pauli_order": "pauli_order", "readout": "readout",
                "norm": "norm"}
    (key, value), = change.items()
    assert all(getattr(a, expected[key]) == value for a in attn)
    logp, loss = model(torch.randint(0, VOCAB, (2, 9)), torch.randint(0, VOCAB, (2, 9)))
    assert torch.isfinite(loss)


def test_fp16_autocast_gives_finite_loss_and_gradients() -> None:
    """CPU-simulated AMP: embeddings and MLP may run in reduced precision, the interference
    block and the Born head run in fp32 (CLAUDE.md section 6)."""
    torch.manual_seed(0)
    model = build_model(tiny(dropout=0.1), VOCAB)
    idx = torch.randint(0, VOCAB, (2, 12))
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        logp, loss = model(idx, idx)
    assert logp.dtype == torch.float32 and torch.isfinite(loss) and torch.isfinite(logp).all()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_no_complex_parameters_and_think_steps_are_refused() -> None:
    assert not any(p.is_complex() for p in build_model(tiny(), VOCAB).parameters())
    with pytest.raises(NotImplementedError, match="think steps"):
        build_model(tiny(think_steps=2), VOCAB)


@pytest.mark.parametrize("tied", [False, True])
def test_softmax_head_option_is_the_baselines_head(tied: bool) -> None:
    """born_head=false (decision D2): the same head as softmax_gpt, so the two models then
    differ in the attention blocks only."""
    torch.manual_seed(0)
    quantum = build_model(tiny(born_head=False, tie_embeddings=tied), VOCAB)
    softmax = build_model(tiny(name="softmax_gpt", tie_embeddings=tied), VOCAB)
    outside = lambda m: {k: v.shape for k, v in m.state_dict().items() if ".attn." not in k}  # noqa: E731
    assert outside(quantum) == outside(softmax)
    assert (quantum.head.out.weight is quantum.tok.weight) == tied
    logp, _ = quantum(torch.randint(0, VOCAB, (2, 7)))
    torch.testing.assert_close(logp.exp().sum(-1), torch.ones(2, 7), atol=1e-5, rtol=0)


def test_attention_stats_use_no_randomness_and_restore_the_mode() -> None:
    torch.manual_seed(0)
    model = build_model(tiny(dropout=0.3), VOCAB).train()
    idx = torch.randint(0, VOCAB, (2, 10))
    state = torch.get_rng_state()
    stats = attention_stats(model, idx)
    assert torch.equal(torch.get_rng_state(), state) and model.training
    assert set(stats) == {f"l{i}_{k}" for i in range(2) for k in ("beta_min", "beta_max", "entropy", "norm2")}
    assert stats["l0_beta_min"] == stats["l0_beta_max"] == pytest.approx(1.0)
    assert 0 < stats["l0_entropy"] <= 1 and stats["l0_norm2"] > 0
    assert not any(a.record_stats for a in interference_layers(model))
    assert attention_stats(build_model(tiny(name="softmax_gpt"), VOCAB), idx) == {}


def test_attention_stats_ignores_right_padding(model) -> None:
    idx = torch.randint(1, VOCAB, (2, 10), generator=torch.Generator().manual_seed(3))
    padded = torch.cat([idx, torch.zeros(2, 6, dtype=torch.long)], dim=1)
    unpadded_stats = attention_stats(model, idx)
    padded_stats = attention_stats(model, padded)
    for k, v in unpadded_stats.items():
        assert padded_stats[k] == pytest.approx(v, abs=1e-5), k
    assert all(a.record_mask is None for a in interference_layers(model))

    ragged = idx.clone()
    ragged[1, 6:] = 0
    row0 = attention_stats(model, idx[:1])
    row1 = attention_stats(model, idx[1:2, :6])
    ragged_stats = attention_stats(model, ragged)
    for i in range(2):
        # entropy_frac averages over positions 1..T-1 (9 for row0, 5 for row1)
        expected_ent = (9 * row0[f"l{i}_entropy"] + 5 * row1[f"l{i}_entropy"]) / 14
        assert ragged_stats[f"l{i}_entropy"] == pytest.approx(expected_ent, abs=1e-5)
        # norm2 averages over all real positions (10 for row0, 6 for row1)
        expected_n2 = (10 * row0[f"l{i}_norm2"] + 6 * row1[f"l{i}_norm2"]) / 16
        assert ragged_stats[f"l{i}_norm2"] == pytest.approx(expected_n2, abs=1e-5)


def test_a7c_collapses_each_softmax_head() -> None:
    torch.manual_seed(0)
    collapsed = build_model(tiny(name="softmax_gpt", early_collapse=True), VOCAB)
    torch.manual_seed(0)
    plain = build_model(tiny(name="softmax_gpt"), VOCAB)
    assert {k: v.shape for k, v in collapsed.state_dict().items()} == \
        {k: v.shape for k, v in plain.state_dict().items()}
    idx = torch.randint(0, VOCAB, (2, 9))
    captured = {}
    proj = collapsed.blocks[0].attn.proj
    hook = proj.register_forward_hook(lambda m, inp, out: captured.setdefault("y", inp[0]))
    collapsed(idx)
    hook.remove()
    heads = captured["y"].reshape(2, 9, 2, 8)                     # (B, T, H, d_head)
    torch.testing.assert_close(heads.abs().sum(-1), torch.ones(2, 9, 2))       # one +-1 per head
    assert ((heads == 0) | (heads.abs() == 1)).all()
    assert not torch.allclose(collapsed(idx)[0], plain(idx)[0])


def test_registry_resolves_the_matched_width_once() -> None:
    cfg = tiny(name="softmax_gpt", match_params_to="quantum_gpt")
    model = build_model(cfg, VOCAB)
    assert model.blocks[0].mlp.fc.out_features != 4 * cfg.d_model
    assert cfg.match_params_to == "quantum_gpt" and cfg.mlp_hidden is None    # the config is not changed
    assert dataclasses.replace(cfg).mlp_hidden is None
