"""Build the three-tier ProsQA thesis benchmark table (Markdown + IEEE LaTeX booktabs).

Read-only script that aggregates:
  - Tier 1: published ProsQA results (iCoT, Coconut, GPT-2, Zhu et al.), as reported.
            Context only: other model sizes, pretraining, test subsets and metrics.
  - Tier 2: off-the-shelf instruct LLMs from `results/external_llm_eval.jsonl`.
  - Tier 3: the models trained here from `results/runs.jsonl` (with a fallback scan of
            `results/*/final.json`). Only this tier enters the statistical comparisons
            (CLAUDE.md section 7, amendment A-7): Q1-circuit vs B1_zhu_sym, and vs A8.

Unrun models are shown as `Pending`.

Usage:
    python scripts/build_thesis_benchmark_table.py
    python scripts/build_thesis_benchmark_table.py --root /path/to/Stage_C_ProsQA_01 --extra_roots /path/to/Zhu_Run_02
    python scripts/build_thesis_benchmark_table.py --format both --out_md table.md --out_tex table.tex
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

from qair.paths import resolve_paths

# Tier 1: published ProsQA results, as reported (CLAUDE.md section 7, amendment A-7).
# They are NOT comparable with Tiers 2-3: other model sizes, pretraining, test subsets and
# metrics (final-answer match, no fewer-parents breakdown). Shown for context only.
COCONUT_SETTING = "Hao et al. 2024, Table 1: pretrained GPT-2, fine-tuned; all 500 test problems"
ZHU_SETTING = "Zhu et al. 2025: from scratch, symbolic input, 3-4-hop problems"
PUBLISHED_RESULTS: list[dict[str, str]] = [
    {"model": "iCoT (implicit CoT)", "params": "124M", "test_acc": "98.2%", "rule_wrong": "—",
     "notes": COCONUT_SETTING},
    {"model": "Coconut (continuous latent CoT)", "params": "124M", "test_acc": "97.0%", "rule_wrong": "—",
     "notes": COCONUT_SETTING},
    {"model": "GPT-2, CoT", "params": "124M", "test_acc": "77.5%", "rule_wrong": "—", "notes": COCONUT_SETTING},
    {"model": "GPT-2, no CoT", "params": "124M", "test_acc": "76.7%", "rule_wrong": "—", "notes": COCONUT_SETTING},
    {"model": "Zhu et al., 12-layer transformer, CoT", "params": "—", "test_acc": "83%", "rule_wrong": "—",
     "notes": ZHU_SETTING},
    {"model": "Zhu et al., 2-layer transformer, no CoT", "params": "—", "test_acc": "~75%", "rule_wrong": "—",
     "notes": ZHU_SETTING + " (the setting B1_zhu_sym reproduces)"},
]

TIER_TITLES = (
    "Tier 1: published results (context only; other models, training, test subsets and metrics)",
    "Tier 2: off-the-shelf instruct LLMs, no training (answer parsed from generated text)",
    "Tier 3: trained from scratch here (zhu_sym recipe; two-candidate collapse; test 3-4 hops, n = 419)",
)

# Pinned Tier 3 reference baseline (CLAUDE.md section 12, 3 seeds in Zhu_Run_02)
REF_B1_ZHU_SYM = {
    "params": "14.60M",
    "test_acc": "67.7 ± 3.2%",
    "rule_wrong": "43.5 ± 7.4%",
    "ood_acc": "70.4 ± 4.3%",
    "notes": "3 seeds, ref (Zhu_Run_02)",
}

MODE_LABELS = {"cot": "CoT", "zero_shot": "Zero-shot"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def load_run_records(roots: list[Path]) -> dict[str, list[dict[str, Any]]]:
    """Load and deduplicate finished run records by (exp_id, seed) across all roots."""
    dedup: dict[tuple[str, int], dict[str, Any]] = {}
    for root in roots:
        res_dir = root / "results"
        candidates = _read_jsonl(res_dir / "runs.jsonl")
        if res_dir.is_dir():
            for final_path in sorted(res_dir.glob("*/final.json")):
                try:
                    candidates.append(json.loads(final_path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue
        for rec in candidates:
            exp_id = rec.get("exp_id")
            seed = rec.get("seed")
            metrics = rec.get("metrics")
            if not exp_id or seed is None or not isinstance(metrics, dict):
                continue
            key = (str(exp_id), int(seed))
            prev = dedup.get(key)
            if prev is None or str(rec.get("finished_at", "")) >= str(prev.get("finished_at", "")):
                dedup[key] = rec

    grouped: dict[str, list[dict[str, Any]]] = {}
    for (exp_id, _), rec in sorted(dedup.items()):
        grouped.setdefault(exp_id, []).append(rec)
    return grouped


def load_llm_records(roots: list[Path]) -> list[dict[str, Any]]:
    """Load and deduplicate external LLM eval summaries by (model_id, mode)."""
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for root in roots:
        for rec in _read_jsonl(root / "results" / "external_llm_eval.jsonl"):
            model_id = rec.get("model_id")
            mode = rec.get("mode")
            if not model_id or not mode or not isinstance(rec.get("metrics"), dict):
                continue
            key = (str(model_id), str(mode))
            prev = dedup.get(key)
            if prev is None or str(rec.get("finished_at", "")) >= str(prev.get("finished_at", "")):
                dedup[key] = rec
    return [dedup[k] for k in sorted(dedup)]


def _fmt_pct_mean_std(records: list[dict[str, Any]], block: str, metric: str) -> str:
    vals = [
        float(r["metrics"][block][metric])
        for r in records
        if block in r["metrics"] and r["metrics"][block].get(metric) is not None
    ]
    if not vals:
        return "Pending"
    mean = statistics.fmean(vals) * 100.0
    if len(vals) == 1:
        return f"{mean:.1f}%"
    std = statistics.stdev(vals) * 100.0
    return f"{mean:.1f} ± {std:.1f}%"


def _fmt_params(records: list[dict[str, Any]], fallback: str) -> str:
    for r in records:
        p = r.get("params_real")
        if isinstance(p, (int, float)) and p > 0:
            return f"{p / 1e6:.2f}M"
    return fallback


def _fmt_single_pct(val: Any) -> str:
    return "—" if val is None else f"{float(val) * 100.0:.1f}%"


def build_rows(runs: dict[str, list[dict[str, Any]]], llms: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, str]]]]:
    """Assemble all three tiers into structured display rows."""
    tier1 = list(PUBLISHED_RESULTS)

    tier2: list[dict[str, str]] = []
    if llms:
        for rec in llms:
            mode_label = MODE_LABELS.get(rec["mode"], rec["mode"])
            m34 = rec["metrics"].get("test_3_4") or {}
            mall = rec["metrics"].get("overall") or {}
            n_rw = m34.get("n_rule_wrong", "?")
            overall_str = _fmt_single_pct(mall.get("acc"))
            note = f"test 3-4 hops; all 500 test problems: {overall_str}; rule-wrong n = {n_rw}"
            size = re.search(r"(\d+(?:\.\d+)?)B", str(rec["model_id"]))
            tier2.append({
                "model": f"{rec['model_id']} ({mode_label})",
                "params": f"{size.group(1)}B" if size else "pretrained",
                "test_acc": _fmt_single_pct(m34.get("acc")),
                "rule_wrong": _fmt_single_pct(m34.get("acc_rule_wrong")),
                "notes": note,
            })
    else:
        tier2.append({
            "model": "Qwen/Qwen2.5-0.5B-Instruct (CoT)",
            "params": "0.5B",
            "test_acc": "Pending",
            "rule_wrong": "Pending",
            "notes": "External LLM eval not run yet",
        })

    tier3: list[dict[str, str]] = [
        {
            "model": "Fewer-parents rule (no learning)",
            "params": "0",
            "test_acc": "65.2%",
            "rule_wrong": "0.0%",
            "notes": "Pick the candidate with fewer incoming edges: the floor to beat",
        }
    ]

    b1_label = "Softmax-attention transformer (B1_zhu_sym)"
    b1_recs = runs.get("B1_zhu_sym", [])
    if b1_recs:
        tier3.append({
            "model": b1_label,
            "params": _fmt_params(b1_recs, REF_B1_ZHU_SYM["params"]),
            "test_acc": _fmt_pct_mean_std(b1_recs, "test", "acc"),
            "rule_wrong": _fmt_pct_mean_std(b1_recs, "test", "acc_rule_wrong"),
            "notes": f"Classical baseline, same model except the attention; {len(b1_recs)} seed(s)",
        })
    else:
        tier3.append({
            "model": b1_label,
            "params": REF_B1_ZHU_SYM["params"],
            "test_acc": REF_B1_ZHU_SYM["test_acc"],
            "rule_wrong": REF_B1_ZHU_SYM["rule_wrong"],
            "notes": "Classical baseline, same model except the attention; " + REF_B1_ZHU_SYM["notes"],
        })

    if "A5" in runs:
        a5_recs = runs["A5"]
        tier3.append({
            "model": "Parameter-matched softmax transformer (A5)",
            "params": _fmt_params(a5_recs, "12.65M"),
            "test_acc": _fmt_pct_mean_std(a5_recs, "test", "acc"),
            "rule_wrong": _fmt_pct_mean_std(a5_recs, "test", "acc_rule_wrong"),
            "notes": f"MLP narrowed to Q1-circuit's parameter count; {len(a5_recs)} seed(s)",
        })

    for exp_id, label, default_params, role_note in (
        ("A8", "Decoherent control: interference removed (A8)", "12.65M",
         "Same parameters as Q1-circuit; mixes values as a classical mixture, so no phases cancel"),
        ("Q1_circuit", "Interference attention, circuit gates (Q1-circuit)", "12.65M",
         "Main model: complex amplitudes, unitary circuit gates, Born-rule attention"),
    ):
        recs = runs.get(exp_id, [])
        if recs:
            tier3.append({
                "model": label,
                "params": _fmt_params(recs, default_params),
                "test_acc": _fmt_pct_mean_std(recs, "test", "acc"),
                "rule_wrong": _fmt_pct_mean_std(recs, "test", "acc_rule_wrong"),
                "notes": f"{len(recs)} seed(s), live",
            })
        else:
            tier3.append({
                "model": label,
                "params": default_params,
                "test_acc": "Pending",
                "rule_wrong": "Pending",
                "notes": role_note,
            })

    return list(zip(TIER_TITLES, (tier1, tier2, tier3)))


def render_markdown(tiers: list[tuple[str, list[dict[str, str]]]]) -> str:
    lines = [
        "| Tier / Model | Real Params | Test Acc | Rule-Wrong Acc (n=82) | Setting / Notes |",
        "|---|---:|---:|---:|---|",
    ]
    for title, rows in tiers:
        lines.append(f"| **{title}** | | | | |")
        for r in rows:
            lines.append(
                f"| {r['model']} | {r['params']} | {r['test_acc']} | {r['rule_wrong']} | {r['notes']} |"
            )
    return "\n".join(lines)


def _tex_escape(text: str) -> str:
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
        ("±", r"$\pm$"),
        ("—", "---"),
        ("–", "--"),
    )
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def render_latex(tiers: list[tuple[str, list[dict[str, str]]]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{ProsQA results. Only the models trained here (bottom tier: from scratch, "
        r"\texttt{zhu\_sym} recipe, two-candidate collapse, 3--4-hop test, $n = 419$; rule-wrong $n = 82$) "
        r"are compared statistically. Published results use pretrained or larger models, other test subsets "
        r"and other metrics, and are shown for context only. Parameters are real degrees of freedom.}",
        r"\label{tab:prosqa_benchmark}",
        r"\small",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Model & Params & Test Acc & Rule-Wrong (n=82) \\",
        r"\midrule",
    ]
    for i, (title, rows) in enumerate(tiers):
        lines.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{_tex_escape(title)}}}}} \\")
        for r in rows:
            lines.append(
                f"{_tex_escape(r['model'])} & {_tex_escape(r['params'])} & "
                f"{_tex_escape(r['test_acc'])} & {_tex_escape(r['rule_wrong'])} \\\\"
            )
        if i < len(tiers) - 1:
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _atomic_write(text: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        tmp.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--root", type=Path, default=None, help="Primary run group root (default: QAIR_ROOT or workspace)")
    p.add_argument("--extra_roots", nargs="*", type=Path, default=[], help="Additional run group roots (e.g. Zhu_Run_02)")
    p.add_argument("--format", choices=("both", "markdown", "latex"), default="both", help="Output format (default: both)")
    p.add_argument("--out_md", type=Path, default=None, help="Optional path to write Markdown table")
    p.add_argument("--out_tex", type=Path, default=None, help="Optional path to write LaTeX booktabs table")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    primary = Path(args.root).expanduser().resolve() if args.root else resolve_paths(create=False).root
    roots = [primary, *(Path(r).expanduser().resolve() for r in args.extra_roots)]

    runs = load_run_records(roots)
    llms = load_llm_records(roots)
    tiers = build_rows(runs, llms)

    md = render_markdown(tiers)
    tex = render_latex(tiers)

    if args.format in ("both", "markdown"):
        print("### ProsQA Benchmark Table (Markdown)\n")
        print(md)
        print()
    if args.format in ("both", "latex"):
        print("### ProsQA Benchmark Table (IEEE LaTeX booktabs)\n")
        print(tex)
        print()
    if args.out_md is not None:
        _atomic_write(md, args.out_md)
        print(f"wrote markdown -> {args.out_md}")
    if args.out_tex is not None:
        _atomic_write(tex, args.out_tex)
        print(f"wrote latex    -> {args.out_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
