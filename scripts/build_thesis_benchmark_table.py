"""Build the three-tier ProsQA thesis benchmark table (Markdown + IEEE LaTeX booktabs).

Read-only script that aggregates:
  - Tier 1: Published SOTA results on ProsQA (iCoT, Coconut, Zhu et al., GPT-2).
  - Tier 2: Live external LLM evaluations from `results/external_llm_eval.jsonl`.
  - Tier 3: Controlled local baselines & quantum models from `results/runs.jsonl`
            (with fallback scan of `results/*/final.json`).

Unrun models are shown gracefully as `Pending`.

Usage:
    python scripts/build_thesis_benchmark_table.py
    python scripts/build_thesis_benchmark_table.py --root /path/to/Stage_C_ProsQA_01 --extra_roots /path/to/Zhu_Run_02
    python scripts/build_thesis_benchmark_table.py --format both --out_md table.md --out_tex table.tex
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from typing import Any

from qair.paths import resolve_paths

# Tier 1: Published ProsQA SOTA baselines (overall / 3-4 hop exact-match as reported in literature)
PUBLISHED_SOTA: list[dict[str, str]] = [
    {"model": "iCoT", "params": "124M", "test_acc": "98.2%", "rule_wrong": "—", "notes": "Published SOTA"},
    {"model": "Coconut", "params": "124M", "test_acc": "97.0%", "rule_wrong": "—", "notes": "Published SOTA"},
    {"model": "Zhu et al. (12L CoT)", "params": "85M+", "test_acc": "83.0%", "rule_wrong": "—", "notes": "Published SOTA"},
    {"model": "GPT-2 CoT", "params": "124M", "test_acc": "77.5%", "rule_wrong": "—", "notes": "Published SOTA"},
    {"model": "GPT-2 No-CoT", "params": "124M", "test_acc": "76.7%", "rule_wrong": "—", "notes": "Published SOTA"},
]

# Pinned Tier 3 reference baseline (CLAUDE.md section 12, 3 seeds in Zhu_Run_02)
REF_B1_ZHU_SYM = {
    "params": "14.60M",
    "test_acc": "67.7 ± 3.3%",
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
    tier1 = list(PUBLISHED_SOTA)

    tier2: list[dict[str, str]] = []
    if llms:
        for rec in llms:
            mode_label = MODE_LABELS.get(rec["mode"], rec["mode"])
            m34 = rec["metrics"].get("test_3_4") or {}
            mall = rec["metrics"].get("overall") or {}
            n_rw = m34.get("n_rule_wrong", "?")
            overall_str = _fmt_single_pct(mall.get("acc"))
            note = f"Live LLM (all={overall_str}, rw n={n_rw})"
            tier2.append({
                "model": f"{rec['model_id']} ({mode_label})",
                "params": "Pretrained",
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
            "model": "Fewer-Parents Heuristic",
            "params": "0",
            "test_acc": "65.2%",
            "rule_wrong": "0.0%",
            "notes": "Shortcut baseline (no learning)",
        }
    ]

    b1_recs = runs.get("B1_zhu_sym", [])
    if b1_recs:
        tier3.append({
            "model": "B1_zhu_sym (Softmax GPT)",
            "params": _fmt_params(b1_recs, REF_B1_ZHU_SYM["params"]),
            "test_acc": _fmt_pct_mean_std(b1_recs, "test", "acc"),
            "rule_wrong": _fmt_pct_mean_std(b1_recs, "test", "acc_rule_wrong"),
            "notes": f"{len(b1_recs)} seed(s), live",
        })
    else:
        tier3.append({
            "model": "B1_zhu_sym (Softmax GPT)",
            "params": REF_B1_ZHU_SYM["params"],
            "test_acc": REF_B1_ZHU_SYM["test_acc"],
            "rule_wrong": REF_B1_ZHU_SYM["rule_wrong"],
            "notes": REF_B1_ZHU_SYM["notes"],
        })

    if "A5" in runs:
        a5_recs = runs["A5"]
        tier3.append({
            "model": "A5 (Softmax Matched)",
            "params": _fmt_params(a5_recs, "12.65M"),
            "test_acc": _fmt_pct_mean_std(a5_recs, "test", "acc"),
            "rule_wrong": _fmt_pct_mean_std(a5_recs, "test", "acc_rule_wrong"),
            "notes": f"{len(a5_recs)} seed(s), live",
        })

    for exp_id, label, default_params, role_note in (
        ("A8", "A8 (Decoherent Control)", "12.65M", "Incoherent mixture control"),
        ("Q1_circuit", "Q1_circuit (Quantum Interference)", "12.65M", "Main model (coherent, circuit)"),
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

    return [
        ("Tier 1: Published SOTA on ProsQA", tier1),
        ("Tier 2: External Live LLM (Exact ProsQA Test)", tier2),
        ("Tier 3: Controlled Baselines & Quantum Model (zhu_sym)", tier3),
    ]


def render_markdown(tiers: list[tuple[str, list[dict[str, str]]]]) -> str:
    lines = [
        "| Tier / Model | Real Params | Test 3–4 Acc | Rule-Wrong Acc (n=82) | Notes |",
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
        r"\caption{ProsQA Benchmark Comparison Across Published SOTA, External Pretrained LLMs, and Controlled \texttt{zhu\_sym} Models.}",
        r"\label{tab:prosqa_benchmark}",
        r"\small",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Model & Params & Test 3--4 Acc & Rule-Wrong (n=82) \\",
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
