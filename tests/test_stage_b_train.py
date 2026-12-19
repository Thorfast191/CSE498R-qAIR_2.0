"""Tests for Stage B training (CLAUDE.md section 7): configs, the blocked layout, the
datasets and their per-epoch re-layout, the K-candidate evaluation, the freeze guard, the
Stage B trainer (exact resume, step budget, records), calibration and the Kaggle driver.
CPU only; the suites are shrunk so every test runs in seconds."""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest
import torch

from qair import config as qconfig
from qair.config import ConfigError, load_config
from qair.models.registry import build_model
from qair.paths import resolve_paths
from qair.tasks import TASKS, calibrate, frozen
from qair.tasks import core, data as tdata
from qair.tasks import elimination, retrieval
from qair.tasks.core import VOCAB_SIZE, encode
from qair.tasks.data import SynthDataset, evaluate_synth
from qair.train import make_trainer, train
from qair.utils.ckpt import load_checkpoint
from qair.utils.logging import read_csv
from qair.utils.params import count_real_params

REPO = Path(__file__).resolve().parents[1]
STAGE_B = REPO / "configs" / "experiments" / "stage_b"


@pytest.fixture
def small_suites(monkeypatch):
    """Shrink the generated splits (the suite cache is cleared before and after)."""
    tdata._suite.cache_clear()
    for name, value in (("N_TRAIN", 96), ("N_VALID", 40), ("N_TEST", 40), ("N_OOD", 20)):
        monkeypatch.setattr(tdata, name, value)
    yield
    tdata._suite.cache_clear()


def tiny(root: Path, task: str = "t3", *overrides: str):
    """A tiny softmax model on a shrunk suite: smoke exp_id, so the freeze guard lets it run."""
    return load_config(STAGE_B / f"A5_{task}.yaml", [
        f"paths.root={root}", "exp_id=smoke_test", "data.train_subset=64", "model.n_qubits=3",
        "model.n_layers=2", "train.batch_size=16", "train.max_steps=20", "train.eval_every=5",
        "train.ckpt_every=5", "train.log_every=1", "train.lr=3e-3", "model.dropout=0", *overrides])


# ------------------------------------------------------------------------------- configs
def test_config_constants_match_the_tasks_package() -> None:
    assert set(qconfig.SYNTH_TASKS) <= set(TASKS)
    assert qconfig.SYNTH_LAYOUTS == core.LAYOUTS and qconfig.SYNTH_FORMATS == core.FORMATS


@pytest.mark.parametrize("task", ["t1", "t3"])
def test_stage_b_configs_resolve_to_the_pre_registered_recipe(task: str) -> None:
    cfg = load_config(STAGE_B / f"A5_{task}.yaml")
    m, t, d = cfg.model, cfg.train, cfg.data
    assert (m.n_qubits, m.n_heads, m.n_layers, m.d_model, m.input_slots) == (5, 4, 4, 128, 3)
    assert (m.dropout, m.tie_embeddings, m.activation) == (0.1, True, "gelu_tanh")
    assert (t.lr_schedule, t.warmup_steps, list(t.betas), t.weight_decay, t.weight_decay_params) == \
        ("constant", 0, [0.9, 0.999], 0.01, "all")
    assert (t.grad_clip, t.batch_size, t.max_steps, t.eval_every, t.patience) == (None, 64, 20000, 500, 10)
    assert (d.name, d.format, d.layout, d.reshuffle_each_epoch) == (task, "slots", "random", True)
    assert re.fullmatch(rf"A5_{task}_q5_n8000_st20000p10_[0-9a-f]{{6}}_s0", cfg.run_name)


@pytest.mark.parametrize("task", ["t1", "t3"])
def test_a5_is_matched_to_q1_and_a8_equals_q1_at_the_stage_b_shape(task: str) -> None:
    count = {name: count_real_params(build_model(load_config(STAGE_B / f"{name}_{task}.yaml").model, VOCAB_SIZE))
             for name in ("Q1", "A5", "A8")}
    assert abs(count["A5"] - count["Q1"]) <= 0.01 * count["Q1"]
    assert count["A8"] == count["Q1"]


@pytest.mark.parametrize("override", [
    "data.format=text", "model.input_slots=1", "data.layout=diagonal", "train.max_steps=0",
    "data.relabel_nodes=true", "data.task_knobs={strata: []}", "eval.final_splits=[train]"])
def test_invalid_stage_b_settings_are_rejected(override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(STAGE_B / "A5_t3.yaml", [override])


def test_stage_b_keys_are_prosqa_errors_and_leave_prosqa_names_alone() -> None:
    with pytest.raises(ConfigError):
        load_config(REPO / "configs" / "experiments" / "A5.yaml", ["data.layout=blocked"])
    with pytest.raises(ConfigError):
        load_config(REPO / "configs" / "experiments" / "A5.yaml", ["data.task_knobs={n_extra: 2}"])
    name = load_config(REPO / "configs" / "experiments" / "B1_zhu_sym.yaml").run_name
    assert name == "B1_zhu_sym_q6_nfull_e300poff_3d7545_s0"      # the finished Drive run


def test_token_format_needs_one_input_slot() -> None:
    cfg = load_config(STAGE_B / "A5_t3.yaml", ["data.format=tokens", "model.input_slots=1"])
    assert cfg.data.format == "tokens"


# ------------------------------------------------------------------------------- layouts
@pytest.mark.parametrize("fmt", ["slots", "tokens"])
def test_blocked_layout_moves_the_query_first_and_groups_the_has_facts(fmt: str) -> None:
    p = elimination.generate(random.Random(3), 2)
    a, b = encode(p, fmt, "random"), encode(p, fmt, "blocked")
    assert (a.target, a.candidate_ids) == (b.target, b.candidate_ids)
    assert Counter(map(str, a.ids)) == Counter(map(str, b.ids)) and len(a.ids) == len(b.ids)
    if fmt == "slots":
        assert b.ids[1][1] == core.QUERY
        relations = [item[1] for item in b.ids[2:2 + len(p.facts)]]
        has = core.rel("HAS")
        assert relations == sorted(relations, key=lambda r: r != has)   # HAS block, then evidence
        evidence = [f for f in p.facts if f[1] != "HAS"]
        assert [item for item in b.ids if item[1] in (core.rel("FITS"), core.rel("EXCLUDES"))] == \
               [(core.sym(s), core.rel(r), core.sym(o)) for s, r, o in evidence]   # stored order kept
    else:
        assert b.ids[1:3] == [core.QUERY, core.sym(p.query)]
    with pytest.raises(ValueError):
        encode(p, fmt, "sorted")


def test_lengths_are_fixed_per_task_and_per_p() -> None:
    rng = random.Random(0)
    assert {len(encode(elimination.generate(rng, d), "slots").ids) for d in range(4) for _ in range(5)} == {43}
    for P in (8, 16, 32):
        assert {len(encode(retrieval.generate(rng, P), "slots").ids) for _ in range(5)} == {P + 7}


# ------------------------------------------------------------------------------- data
def test_relayout_is_a_pure_function_of_seed_epoch_and_index() -> None:
    problems = [elimination.generate(random.Random(i), i % 4) for i in range(6)]
    a, b = SynthDataset(problems, "slots", reshuffle=True), SynthDataset(problems, "slots", reshuffle=True)
    a.set_epoch(1, 4)
    b.set_epoch(1, 4)
    assert [a[i].ids for i in range(6)] == [b[i].ids for i in range(6)]
    b.set_epoch(1, 5)
    assert [a[i].ids for i in range(6)] != [b[i].ids for i in range(6)]
    for i in range(6):                         # same problem: same facts and candidates, new order
        assert sorted(a.problem(i).facts) == sorted(problems[i].facts)
        assert a.problem(i).answer == problems[i].answer
    fixed = SynthDataset(problems, "slots")
    fixed.set_epoch(1, 4)                      # no reshuffle: always the stored order
    assert [fixed[i].ids for i in range(6)] == [encode(p, "slots").ids for p in problems]


def test_nested_training_sets_and_the_fingerprint(small_suites, tmp_path) -> None:
    small = tdata.build_synth_data(tiny(tmp_path, "t3", "data.train_subset=32"))
    large = tdata.build_synth_data(tiny(tmp_path, "t3", "data.train_subset=full"))
    assert large.train.problems[:32] == small.train.problems and len(large.train) == 96
    assert small.fingerprint == large.fingerprint and re.fullmatch(r"[0-9a-f]{12}", small.fingerprint)
    other = tdata.build_synth_data(tiny(tmp_path, "t3", "data.task_knobs={n_extra: 2}"))
    assert other.fingerprint != small.fingerprint
    assert {len(p.facts) for p in other.splits["valid"].problems} == {36}
    p_knob = tdata.build_synth_data(tiny(tmp_path, "t1", "data.task_knobs={strata: [64]}"))
    assert {p.stratum for p in p_knob.splits["valid"].problems} == {64}


class Oracle(torch.nn.Module):
    """Puts its mass on the answer (or on a fixed candidate index) at the answer position."""

    def __init__(self, dataset: SynthDataset, pick: int | None = None) -> None:
        super().__init__()
        self.dataset, self.pick = dataset, pick
        self.calls = 0

    def forward(self, ids: torch.Tensor):
        B, T = ids.shape[:2]
        logits = torch.zeros(B, T, VOCAB_SIZE)
        start = self.calls
        self.calls += B
        for j in range(B):
            e = self.dataset[start + j]
            token = e.target if self.pick is None else e.candidate_ids[self.pick]
            logits[j, :, token] = 10.0
        return logits.log_softmax(-1), None


def test_k_candidate_evaluation_scores_rows_strata_and_status() -> None:
    problems = [elimination.generate(random.Random(i), i % 4) for i in range(40)]
    ds = SynthDataset(problems, "slots")
    perfect = evaluate_synth(Oracle(ds), ds, torch.device("cpu"), batch_size=7)
    assert perfect.metrics["acc"] == 1.0 and perfect.metrics["acc_dose"] == 1.0
    assert set(perfect.metrics["by_stratum"]) == {"0", "1", "2", "3"} and len(perfect.rows) == 40
    first = evaluate_synth(Oracle(ds, pick=0), ds, torch.device("cpu"), batch_size=7)
    expected = sum(p.answer_index == 0 for p in problems) / 40
    assert first.metrics["acc"] == pytest.approx(expected)
    wrong = [p.status[0] for p in problems if p.answer_index != 0]
    assert first.metrics["wrong_status"] == {s: c / len(wrong) for s, c in Counter(wrong).items()}
    assert all(r["pred_status"] == problems[r["idx"]].status[0] for r in first.rows)


# ------------------------------------------------------------------------------- freeze guard
def test_the_freeze_guard_allows_only_a5_calibration_and_smoke_runs(monkeypatch) -> None:
    a5 = lambda *o: load_config(STAGE_B / "A5_t3.yaml", list(o))   # noqa: E731
    frozen.check(a5("seed=900"), "abc")                            # calibration: A5 only
    frozen.check(load_config(STAGE_B / "Q1_t3.yaml", ["exp_id=smoke_q1"]), "abc")
    for cfg in (load_config(STAGE_B / "Q1_t3.yaml", ["seed=900"]), load_config(STAGE_B / "A8_t3.yaml", ["seed=901"]),
                a5("seed=0"), load_config(STAGE_B / "Q1_t3.yaml")):
        with pytest.raises(frozen.NotFrozenError):
            frozen.check(cfg, "abc")
    monkeypatch.setitem(frozen.FROZEN, "t3", {"fingerprint": "abc", "lr": 1e-3, "task_knobs": {}, "layout": "random"})
    frozen.check(load_config(STAGE_B / "Q1_t3.yaml", ["train.lr=1e-3"]), "abc")
    for cfg, fp in ((load_config(STAGE_B / "Q1_t3.yaml", ["train.lr=3e-4"]), "abc"),
                    (load_config(STAGE_B / "Q1_t3.yaml", ["train.lr=1e-3"]), "other"),
                    (load_config(STAGE_B / "Q1_t3.yaml", ["train.lr=1e-3", "data.layout=blocked"]), "abc")):
        with pytest.raises(frozen.NotFrozenError):
            frozen.check(cfg, fp)


def test_the_trainer_refuses_a_q1_run_before_the_freeze(small_suites, tmp_path) -> None:
    with pytest.raises(frozen.NotFrozenError):
        make_trainer(load_config(STAGE_B / "Q1_t3.yaml", [f"paths.root={tmp_path}"]))


# ------------------------------------------------------------------------------- trainer
@pytest.mark.parametrize("stop_at", [7, 10])       # mid-epoch (4 steps per epoch), and at an evaluation
def test_stage_b_resume_is_bit_identical(small_suites, tmp_path, stop_at) -> None:
    straight = tiny(tmp_path / "a")
    final_a = train(straight, quiet=True)
    paused = train(tiny(tmp_path / "b", "t3", f"train.stop_after_steps={stop_at}"), quiet=True)
    assert paused["status"] == "paused" and paused["step"] == stop_at
    final_b = train(tiny(tmp_path / "b"), quiet=True)
    res = lambda root: resolve_paths(tiny(root).paths).results / straight.run_name   # noqa: E731
    cols = ("step", "epoch", "loss", "lr", "grad_norm")
    rows = lambda root, name: [{k: r[k] for k in cols if k in r} for r in read_csv(res(root) / name)]  # noqa: E731
    assert len(rows(tmp_path / "a", "train_log.csv")) == 20
    assert rows(tmp_path / "a", "train_log.csv") == rows(tmp_path / "b", "train_log.csv")
    evals = lambda root: [(r["step"], r["acc"], r["lm_loss"]) for r in read_csv(res(root) / "eval_log.csv")]  # noqa: E731
    assert [e[0] for e in evals(tmp_path / "a")] == ["5", "10", "15", "20"]
    assert evals(tmp_path / "a") == evals(tmp_path / "b")
    assert final_a["metrics"] == final_b["metrics"] and final_a["best"] == final_b["best"]


def test_stage_b_run_record_and_predictions(small_suites, tmp_path) -> None:
    cfg = tiny(tmp_path, "t3", "eval.final_splits=[valid, ood]")
    record = train(cfg, quiet=True)
    assert (record["status"], record["steps"]) == ("completed", 20)
    assert set(record["metrics"]) == {"valid", "ood"}
    assert record["task"]["name"] == "t3" and record["task"]["version"] == 2
    assert record["task"]["fingerprint"] == tdata.build_synth_data(cfg).fingerprint
    assert record["settings"]["max_steps"] == 20 and "train_hops" not in record["settings"]
    out = resolve_paths(cfg.paths).results / cfg.run_name
    rows = read_csv(out / "predictions_valid.csv")
    assert len(rows) == 40 and set(rows[0]) == set(tdata.PREDICTION_FIELDS)
    assert not (out / "predictions_test.csv").exists()
    assert len(read_csv(out / "predictions_ood.csv")) == 20
    best = load_checkpoint(resolve_paths(cfg.paths).run_dir(cfg.run_name) / "best.pt")
    assert best["step"] == record["best"]["step"]
    line = json.loads((resolve_paths(cfg.paths).results / "runs.jsonl").read_text().splitlines()[-1])
    assert line["run_name"] == cfg.run_name and "config" not in line


def test_patience_stops_a_stage_b_run(small_suites, tmp_path) -> None:
    record = train(tiny(tmp_path, "t1", "train.lr=0", "train.patience=2", "train.max_steps=100"), quiet=True)
    assert record["status"] == "early_stopped" and record["steps"] == 15   # best at 5, then 2 bad evals


# ------------------------------------------------------------------------------- calibration
def test_calibration_plan_is_a5_at_the_calibration_cells() -> None:
    configs = calibrate.plan(["t1", "t3"], [])
    assert len(configs) == 12 and len({c.run_name for c in configs}) == 12
    for c in configs:
        assert frozen.is_calibration_model(c) and c.seed in frozen.CALIBRATION_SEEDS
        assert c.data.train_subset == {"t1": 2000, "t3": 8000}[c.data.name]
        assert c.train.lr in (3e-4, 1e-3) and c.eval.final_splits == ["valid"]
        frozen.check(c, "any")
    assert {c.train.lr for c in configs} == {3e-4, 1e-3}


def fake_runs(task: str, accs: dict[float, list[dict[str, float]]], fp: str = "f00") -> None:
    """Write final.json records for the calibration runs: lr -> one per-stratum dict per seed."""
    for lr, per_seed in accs.items():
        for seed, per in zip(frozen.CALIBRATION_SEEDS, per_seed):
            cfg = calibrate.run_config(task, lr, seed)
            out = resolve_paths(cfg.paths).results / cfg.run_name
            out.mkdir(parents=True, exist_ok=True)
            valid = {"acc": sum(per.values()) / len(per), "by_stratum": per}
            (out / "final.json").write_text(json.dumps({
                "metrics": {"valid": valid}, "best": {"step": 500}, "task": {"fingerprint": fp},
                "env": {"gpu": "Tesla T4"}}))


@pytest.mark.parametrize("d_accs, verdict", [
    ({"0": 0.95, "1": 0.70, "2": 0.55, "3": 0.50}, True),    # above every d >= 1 threshold
    ({"0": 0.95, "1": 0.58, "2": 0.55, "3": 0.50}, False),   # d = 1 below positive-only (50) + 10
    ({"0": 0.99, "1": 0.95, "2": 0.93, "3": 0.92}, False),   # above 90%
    ({"0": 0.30, "1": 0.25, "2": 0.20, "3": 0.20}, False),   # below chance + 20
])
def test_calibration_report_applies_the_a5_criteria(small_suites, tmp_path, monkeypatch, d_accs, verdict) -> None:
    monkeypatch.setenv("QAIR_ROOT", str(tmp_path))
    low = {s: a / 2 for s, a in d_accs.items()}
    fake_runs("t3", {3e-4: [low] * 3, 1e-3: [d_accs] * 3})
    text, passed = calibrate.report("t3", [])
    assert passed is verdict, text
    assert "chosen lr 0.001" in text and "seed SD 0.0 points" in text


def test_calibration_report_waits_for_every_run_and_checks_suites(small_suites, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QAIR_ROOT", str(tmp_path))
    per = {"8": 0.6, "16": 0.6, "32": 0.6}
    fake_runs("t1", {3e-4: [per] * 2})
    assert calibrate.report("t1", [])[1] is None
    fake_runs("t1", {3e-4: [per] * 3, 1e-3: [per] * 3})
    assert calibrate.report("t1", [])[1] is True
    fake_runs("t1", {1e-3: [per]}, fp="different")
    assert calibrate.report("t1", [])[1] is False


def test_calibration_report_is_saved_under_results(small_suites, tmp_path, monkeypatch) -> None:
    """`report` writes its text next to the runs (a Drive run group keeps it), one file per
    (tasks, settings)."""
    monkeypatch.setenv("QAIR_ROOT", str(tmp_path))
    per = {"8": 0.6, "16": 0.6, "32": 0.6}
    fake_runs("t1", {3e-4: [per] * 3, 1e-3: [per] * 3})
    assert calibrate.main(["report", "--task", "t1"]) == 0
    out = calibrate.report_path(["t1"], [])
    assert out == tmp_path / "results" / "calibration_report_t1_default.txt"
    text = out.read_text()
    assert "calibrate report --task t1" in text and "chosen lr" in text and "-> PASS" in text
    blocked = calibrate.report_path(["t3"], ["data.layout=blocked"])
    assert re.fullmatch(r"calibration_report_t3_[0-9a-f]{6}\.txt", blocked.name)
    assert calibrate.main(["report", "--task", "t3", "--set", "data.layout=blocked"]) == 1   # no runs yet
    assert "not finished" in blocked.read_text()


# ------------------------------------------------------------------------------- Kaggle driver
def test_kaggle_driver_calls_existing_modules_and_configs() -> None:
    nb = json.loads((REPO / "notebooks" / "kaggle_driver.ipynb").read_text())
    source = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    modules = set(re.findall(r"python -m (qair[\w.]*)", source))
    assert {"qair.train", "qair.bench", "qair.tasks.calibrate", "qair.tasks.diagnose",
            "qair.data.preprocess", "qair.report", "qair.eval", "qair.config"} <= modules
    for path in re.findall(r"(configs/\S+\.yaml)", source):
        if "{" not in path:
            assert (REPO / path).exists(), path
    compile(re.sub(r"^(\s*)!.*$", r"\1pass", source, flags=re.M), "kaggle_driver", "exec")   # valid Python


def test_kaggle_settings_give_the_twelve_calibration_runs() -> None:
    import shlex
    nb = json.loads((REPO / "notebooks" / "kaggle_driver.ipynb").read_text())
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    (control_cell,) = [c for c in code_cells if c.startswith("# 1. Control Panel")]
    (cal_cell,) = [c for c in code_cells if c.startswith("# B2. Stage B")]
    calls: list[str] = []
    namespace: dict = {"run_step": lambda cmd, tag="", **kw: calls.append(cmd)}
    exec(control_cell, namespace)  # noqa: S102 - our own notebook cell
    namespace["ACTIVE_SECTION"] = "B"
    namespace["RUN_GROUP"] = "Stage_B_calibration_01"
    exec(cal_cell, namespace)  # noqa: S102 - our own notebook cell
    parsed = calibrate.parser().parse_args(["plan", *shlex.split(namespace["CALIBRATION_ARGS"])])
    assert namespace["CALIBRATION_SET"] == [] and len(calibrate.plan(parsed.task, parsed.set)) == 12
    assert any("python -m qair.tasks.calibrate plan" in c for c in calls)


# ------------------------------------------------------------------------- T1 diagnosis (2026-12-17)
def test_shared_slot_symbols_give_one_vector_per_symbol_in_every_role() -> None:
    """model.slot_symbols=shared: the object slot is the subject table turned by a fixed
    rotation (a buffer, not a parameter), so (a r b) and (b r a) still differ."""
    from qair.tasks.core import SYMBOL_OFFSET, BOS, NONE, TOKEN_ID
    cfg = load_config(STAGE_B / "A5_t1.yaml", ["model.slot_symbols=shared", "model.dropout=0"])
    model = build_model(cfg.model, VOCAB_SIZE).eval()
    R = model.object_rotation
    assert len(model.slot_emb) == 1 and "object_rotation" not in dict(model.named_parameters())
    assert torch.allclose(R @ R.T, torch.eye(R.shape[0]), atol=1e-5)
    a, b, has = SYMBOL_OFFSET + 3, SYMBOL_OFFSET + 7, TOKEN_ID["HAS"]
    emb = lambda s, r, o: model.tok.weight[s] + model.slot_emb[0].weight[r] + model.tok.weight[o] @ R.T  # noqa: E731
    with torch.no_grad():
        x = torch.tensor([[[NONE, BOS, NONE], [a, has, b]], [[NONE, BOS, NONE], [b, has, a]]])
        h = model.drop(model.tok(x[..., 0]) + model.slot_emb[0](x[..., 1]) + model.tok(x[..., 2]) @ R.T)
        assert torch.allclose(h[0, 1], emb(a, has, b)) and not torch.allclose(h[0, 1], h[1, 1], atol=1e-4)
        model(x)                                              # the forward pass takes the same route
    q1 = build_model(load_config(STAGE_B / "Q1_t1.yaml", ["model.slot_symbols=shared"]).model, VOCAB_SIZE)
    assert abs(count_real_params(model) / count_real_params(q1) - 1) < 0.01
    assert count_real_params(model) == count_real_params(build_model(
        load_config(STAGE_B / "A5_t1.yaml").model, VOCAB_SIZE)) - 74 * 128 + 0   # no object table


@pytest.mark.parametrize("fmt", ["slots", "tokens"])
def test_query_at_the_answer_moves_the_query_last_and_drops_the_answer_item(fmt: str) -> None:
    from qair.tasks.core import ANS, QUERY, sym
    p = retrieval.generate(random.Random(3), 8)
    sep, last = encode(p, fmt), encode(p, fmt, query_position="answer")
    assert len(last.ids) == len(sep.ids) - 1 and last.target == sep.target
    if fmt == "slots":
        assert tuple(last.ids[-1]) == (sym(p.query), QUERY, core.NONE)
        assert all(item[1] != ANS for item in last.ids)
    else:
        assert last.ids[-2:] == [QUERY, sym(p.query)] and ANS not in last.ids
    batch = core.collate([last], fmt)
    assert int(batch["answer_pos"][0]) == len(last.ids) - 1 and int(batch["labels"][0, -1]) == sep.target


def test_fresh_epochs_are_new_problems_never_held_out_and_reproducible(small_suites) -> None:
    cfg = load_config(STAGE_B / "A5_t1.yaml", ["data.train_subset=full", "data.fresh_each_epoch=true"])
    data, again = tdata.build_synth_data(cfg), tdata.build_synth_data(cfg)
    epoch0 = list(data.train.problems)
    data.train.set_epoch(0, 1)
    epoch1 = list(data.train.problems)
    again.train.set_epoch(0, 1)
    assert epoch1 == list(again.train.problems) and len(epoch1) == len(epoch0) == 96
    held = {core.exact_key(p) for s in tdata.SPLIT_NAMES for p in data.suite.splits[s]}
    assert not held & {core.exact_key(p) for p in epoch1}
    assert len({core.exact_key(p) for p in epoch1} & {core.exact_key(p) for p in epoch0}) < 5
    assert Counter(p.stratum for p in epoch1) == Counter(p.stratum for p in epoch0)
    data.train.set_epoch(0, 0)
    assert list(data.train.problems) == epoch0 and data.train_fixed.problems == epoch0


def test_track_train_logs_train_accuracy_next_to_valid(small_suites, tmp_path) -> None:
    cfg = tiny(tmp_path, "t1", "eval.track_train=16", "eval.final_splits=[valid]")
    record = train(cfg, quiet=True)
    rows = read_csv(resolve_paths(cfg.paths).results / cfg.run_name / "eval_log.csv")
    assert len(rows) == 4 and all(r["train_acc"] != "" and r["train_lm_loss"] != "" for r in rows)
    assert record["task"]["query_position"] == "separate" and record["task"]["fresh_each_epoch"] is False


@pytest.mark.parametrize("override", ["data.fresh_each_epoch=true", "eval.track_train=10",
                                      "data.query_position=answer"])
def test_stage_b_diagnostic_settings_are_prosqa_errors(override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(REPO / "configs" / "experiments" / "A5.yaml", [override])


@pytest.mark.parametrize("override", ["model.slot_symbols=other", "data.query_position=first", "eval.track_train=-1"])
def test_invalid_diagnostic_values_are_rejected(override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(STAGE_B / "A5_t1.yaml", [override])
    with pytest.raises(ConfigError):
        load_config(STAGE_B / "A5_t1.yaml", ["data.format=tokens", "model.input_slots=1", "model.slot_symbols=shared"])


def test_diagnostic_runs_are_a5_only_on_the_diagnostic_seeds() -> None:
    from qair.tasks import diagnose
    frozen.check(diagnose.run_config("slots_2k"), "abc")
    for cfg in (load_config(STAGE_B / "Q1_t1.yaml", ["exp_id=diag_q1", "seed=990"]),
                load_config(STAGE_B / "A5_t1.yaml", ["exp_id=diag_x", "seed=0"]),
                load_config(STAGE_B / "A5_t1.yaml", ["seed=990"])):
        with pytest.raises(frozen.NotFrozenError):
            frozen.check(cfg, "abc")


def test_each_diagnostic_condition_changes_only_what_it_names() -> None:
    from qair.tasks import diagnose
    base = diagnose.run_config("slots_2k")
    assert frozen.is_calibration_model(base) and base.seed in frozen.DIAGNOSTIC_SEEDS
    assert (base.data.train_subset, base.train.lr, base.train.patience, base.eval.track_train) == (2000, 1e-3, "off", 2000)
    names = {diagnose.run_config(n).run_name for n in diagnose.CONDITIONS}
    assert len(names) == len(diagnose.CONDITIONS)
    expect = {"slots_32k": {"data.train_subset": "full"},
              "slots_fresh": {"data.train_subset": "full", "data.fresh_each_epoch": True},
              "tokens_2k": {"data.format": "tokens", "model.input_slots": 1},
              "shared_qlast_32k": {"data.train_subset": "full", "model.slot_symbols": "shared",
                                   "data.query_position": "answer"}}
    flat = lambda c: {f"{s}.{k}": v for s in ("data", "model", "train") for k, v in vars(getattr(c, s)).items()}  # noqa: E731
    for name, changed in expect.items():
        a, b = flat(base), flat(diagnose.run_config(name))
        assert {k for k in a if a[k] != b[k]} == set(changed), name
        assert all(b[k] == v for k, v in changed.items())


def test_diagnose_report_reads_the_runs(small_suites, tmp_path, monkeypatch) -> None:
    from qair.tasks import diagnose
    monkeypatch.setenv("QAIR_ROOT", str(tmp_path))
    monkeypatch.setattr(diagnose, "TRACK_TRAIN", 16)
    small = ["model.n_qubits=3", "model.n_layers=2", "train.batch_size=16", "train.eval_every=5",
             "train.ckpt_every=5", "data.train_subset=64"]
    assert diagnose.main(["run", "--only", "slots_2k", "--steps", "10", "--set", *small]) == 0
    text = diagnose.report(["slots_2k", "qlast_32k"], 10, small)
    assert "slots_2k          best" in text and "qlast_32k         not run" in text
