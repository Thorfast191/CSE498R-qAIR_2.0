"""Tests for the shared skeleton and the softmax GPT baseline (CPU, tiny sizes)."""
from __future__ import annotations

import math

import pytest
import torch

from qair.config import ModelConfig
from qair.models.registry import build_model, match_mlp_hidden
from qair.models.softmax_gpt import SoftmaxAttention
from qair.utils.params import count_real_params, relative_gap

VOCAB = 37


def tiny(**kw) -> ModelConfig:
    """d_head = 2**3 = 8, d_model = 2 * 8 = 16."""
    return ModelConfig(**{"n_qubits": 3, "n_heads": 2, "n_layers": 2, "max_len": 32, **kw})


@pytest.fixture
def model() -> torch.nn.Module:
    torch.manual_seed(0)
    return build_model(tiny(), VOCAB).eval()


def test_outputs_are_log_probabilities(model) -> None:
    idx = torch.randint(0, VOCAB, (3, 10))
    logp, loss = model(idx)
    assert logp.shape == (3, 10, VOCAB) and loss is None
    assert torch.allclose(logp.exp().sum(-1), torch.ones(3, 10), atol=1e-5)


def test_loss_mean_and_sum_agree_and_ignore_masked(model) -> None:
    idx = torch.randint(0, VOCAB, (2, 8))
    targets = torch.randint(0, VOCAB, (2, 8))
    targets[:, :3] = -100
    _, mean = model(idx, targets)
    _, total = model(idx, targets, reduction="sum")
    assert torch.allclose(total / 10, mean)


def test_causal(model) -> None:
    idx = torch.randint(0, VOCAB, (1, 12))
    changed = idx.clone()
    changed[0, 7:] = (changed[0, 7:] + 1) % VOCAB
    a, _ = model(idx)
    b, _ = model(changed)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-6)
    assert not torch.allclose(a[0, 7:], b[0, 7:])


def test_right_padding_does_not_change_real_positions(model) -> None:
    short = torch.randint(1, VOCAB, (1, 6))
    padded = torch.cat([short, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    a, _ = model(short)
    b, _ = model(padded)
    assert torch.allclose(a, b[:, :6], atol=1e-6)


def test_too_long_input_raises(model) -> None:
    with pytest.raises(ValueError, match="max_len"):
        model(torch.zeros(1, 33, dtype=torch.long))


def test_per_head_temperature_starts_at_one_and_learns() -> None:
    torch.manual_seed(0)
    attn = SoftmaxAttention(d_model=16, n_heads=2, n_layers=1)
    assert torch.equal(attn.temperature(), torch.ones(2))
    x = torch.randn(2, 5, 16)
    attn(x).pow(2).sum().backward()
    assert attn.log_temperature.grad is not None and attn.log_temperature.grad.abs().sum() > 0
    before = attn(x).detach()
    with torch.no_grad():
        attn.log_temperature.fill_(1.0)  # beta = e: sharper attention
    assert not torch.allclose(before, attn(x))


def test_temperature_scales_the_logits() -> None:
    """beta * q.k / sqrt(d_head), checked against a hand-written attention."""
    torch.manual_seed(0)
    attn = SoftmaxAttention(d_model=16, n_heads=2, n_layers=1)
    with torch.no_grad():
        attn.log_temperature.copy_(torch.tensor([0.5, -0.3]))
    x = torch.randn(1, 4, 16)
    q, k, v = attn.qkv(x).view(1, 4, 3, 2, 8).permute(2, 0, 3, 1, 4)
    beta = attn.temperature().view(1, 2, 1, 1)
    scores = beta * q @ k.transpose(-1, -2) / math.sqrt(8)
    scores = scores.masked_fill(torch.triu(torch.ones(4, 4, dtype=torch.bool), 1), float("-inf"))
    expected = attn.proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(1, 4, 16))
    assert torch.allclose(attn(x), expected, atol=1e-6)


def test_width_comes_from_n_qubits() -> None:
    m = build_model(tiny(n_qubits=4, n_heads=4), VOCAB)
    assert m.d_model == 64 and m.tok.weight.shape == (VOCAB, 64)


def test_parameter_count_matches_formula() -> None:
    """Real DOF of the baseline: embeddings + L * block + final LN + head (all real)."""
    cfg = tiny(mlp_hidden=24)
    m = build_model(cfg, VOCAB)
    d, h, L, H, V = cfg.d_model, 24, cfg.n_layers, cfg.n_heads, VOCAB
    block = 2 * d + (3 * d * d + 3 * d) + (d * d + d) + H + 2 * d + (d * h + h) + (h * d + d)
    expected = V * d + cfg.max_len * d + L * block + 2 * d + (d * V + V)
    assert count_real_params(m) == expected == sum(p.numel() for p in m.parameters())


def test_gpt2_initialisation_of_the_skeleton() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(n_qubits=6, n_heads=4, n_layers=4, max_len=512)
    m = build_model(cfg, 70)
    assert m.tok.weight.std().item() == pytest.approx(0.02, rel=0.05)
    assert m.pos.weight.std().item() == pytest.approx(0.02, rel=0.05)
    mlp = m.blocks[0].mlp
    assert mlp.fc.weight.std().item() == pytest.approx(0.02, rel=0.05)
    assert mlp.proj.weight.std().item() == pytest.approx(0.02 / math.sqrt(8), rel=0.05)
    assert torch.equal(mlp.fc.bias, torch.zeros_like(mlp.fc.bias))


def test_registry_rejects_unknown_model_and_think_steps() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model(tiny(name="nope"), VOCAB)
    with pytest.raises(ValueError, match="think_steps"):
        build_model(tiny(think_steps=2), VOCAB)


def test_fp16_autocast_gives_finite_loss_and_fp32_log_probs() -> None:
    """CPU-simulated AMP: the trainer uses fp16 autocast on CUDA; the head and the loss
    must still come out in fp32 and finite."""
    torch.manual_seed(0)
    model = build_model(tiny(), VOCAB)
    idx = torch.randint(0, VOCAB, (2, 12))
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        logp, loss = model(idx, idx)
    assert logp.dtype == torch.float32 and loss.dtype == torch.float32
    assert torch.isfinite(loss) and torch.isfinite(logp).all()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("shape", [(4, 4), (12, 2)])   # (heads, layers): §7 default, Zhu recipe
@pytest.mark.parametrize("scale", [0.8, 1.15])         # narrower and wider MLP than the default
def test_mlp_width_can_match_any_parameter_budget(shape: tuple[int, int], scale: float) -> None:
    """A5 support: resizing only the MLP hits a target real-DOF count within ±1% (§2),
    at the default shape and at the Zhu-recipe shape (12 heads x 64 = 768, 2 layers)."""
    heads, layers = shape
    cfg = ModelConfig(n_qubits=6, n_heads=heads, n_layers=layers, max_len=512)
    vocab = 70
    target = round(scale * count_real_params(build_model(cfg, vocab)))
    hidden = match_mlp_hidden(cfg, vocab, target)
    assert (hidden < 4 * cfg.d_model) == (scale < 1)
    matched = build_model(ModelConfig(**{**cfg.__dict__, "mlp_hidden": hidden}), vocab)
    assert relative_gap(count_real_params(matched), target) < 0.01


def test_mlp_matching_refuses_an_unreachable_budget() -> None:
    with pytest.raises(ValueError, match="cannot reach"):
        match_mlp_hidden(tiny(), VOCAB, 10)
