"""Parameter matching of the Phase 3a ablations (CLAUDE.md sections 2 and 7).

Every ablation is matched to its reference within +-1% real degrees of freedom
(`count_real_params`: a complex number counts as 2). Built from the real experiment YAMLs,
at the zhu_sym shape (symbolic vocabulary, 42 tokens) and at the original base shape.
"""
from __future__ import annotations

import dataclasses

import pytest

from qair.config import config_to_dict, load_config, unused_model_settings
from qair.models.registry import build_model, reference_config
from qair.paths import REPO_ROOT
from qair.utils.params import count_real_params, relative_gap

EXPERIMENTS = REPO_ROOT / "configs" / "experiments"
SYMBOLIC_VOCAB = 42      # fixed symbolic vocabulary (CLAUDE.md section 5)
TEXT_VOCAB = 70          # 62 train word types + 8 special tokens


def params(exp: str, vocab: int = SYMBOLIC_VOCAB, *overrides: str) -> int:
    cfg = load_config(EXPERIMENTS / f"{exp}.yaml", list(overrides))
    return count_real_params(build_model(cfg.model, vocab))


@pytest.mark.parametrize("ablation", ["A1", "A7", "A8"])
def test_quantum_ablations_have_exactly_q1s_parameters(ablation: str) -> None:
    """A1, A7 and A8 change only how the coefficients, mixing or collapse act."""
    assert params(ablation) == params("Q1_circuit")


@pytest.mark.parametrize("ablation", ["A5", "A7c"])
@pytest.mark.parametrize("n_qubits", [4, 5, 6])
def test_classical_controls_match_q1_within_one_percent(ablation: str, n_qubits: int) -> None:
    q = f"model.n_qubits={n_qubits}"
    assert relative_gap(params(ablation, SYMBOLIC_VOCAB, q), params("Q1_circuit", SYMBOLIC_VOCAB, q)) < 0.01


@pytest.mark.parametrize("ablation", ["A5", "A7c"])
def test_classical_controls_match_at_the_original_shape(ablation: str) -> None:
    """4 heads x 4 layers on the text vocabulary (the base.yaml shape)."""
    shape = ["model.n_heads=4", "model.n_layers=4"]
    assert relative_gap(params(ablation, TEXT_VOCAB, *shape), params("Q1_circuit", TEXT_VOCAB, *shape)) < 0.01


def test_reference_of_a5_is_the_main_model_config() -> None:
    """A5 is matched to Q1-circuit exactly as Q1_circuit.yaml configures it."""
    a5 = load_config(EXPERIMENTS / "A5.yaml").model
    q1 = load_config(EXPERIMENTS / "Q1_circuit.yaml").model
    ref = reference_config(a5)
    ignored = set(unused_model_settings(q1))
    differing = {f.name for f in dataclasses.fields(q1)
                 if f.name not in ignored and getattr(ref, f.name) != getattr(q1, f.name)}
    assert differing == set()


def test_a5_is_b1_zhu_sym_with_only_the_mlp_resized() -> None:
    a5 = config_to_dict(load_config(EXPERIMENTS / "A5.yaml"))
    b1 = config_to_dict(load_config(EXPERIMENTS / "B1_zhu_sym.yaml"))
    a5["model"].pop("match_params_to")
    b1["model"].pop("match_params_to")
    a5.pop("exp_id"), b1.pop("exp_id")
    assert a5 == b1
    a7c = config_to_dict(load_config(EXPERIMENTS / "A7c.yaml"))
    assert a7c["model"]["early_collapse"] and a7c["model"]["match_params_to"] == "quantum_gpt"


def test_documented_parameter_counts() -> None:
    """The counts quoted in CLAUDE.md (B1_zhu_sym is the finished Drive run's count)."""
    assert params("B1_zhu_sym") == 14_602_776
    assert params("Q1_circuit") == 12_650_904
    assert params("A5") == 12_650_786


def test_q1_differs_from_the_validated_baseline_in_the_attention_only() -> None:
    """Decision D2: same embeddings, positions, MLPs, LayerNorms and (tied) head as
    B1_zhu_sym, at the real zhu_sym shape; only the attention modules differ."""
    shapes = {}
    for exp in ("Q1_circuit", "B1_zhu_sym"):
        model = build_model(load_config(EXPERIMENTS / f"{exp}.yaml").model, SYMBOLIC_VOCAB)
        assert model.head.out.weight is model.tok.weight
        shapes[exp] = {k: v.shape for k, v in model.state_dict().items() if ".attn." not in k}
    assert shapes["Q1_circuit"] == shapes["B1_zhu_sym"]
