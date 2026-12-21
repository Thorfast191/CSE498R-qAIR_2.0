"""Evaluate an off-the-shelf HuggingFace instruct LLM on the official ProsQA test set.

Uses the exact same test split (`prosqa_test.json`) and fewer-parents heuristic mask
(`acc_rule_wrong`, n=82 on 3-4 hops) as `src/qair/eval.py`. Performs greedy decoding
(`do_sample=False`) in `zero_shot` or `cot` mode, extracts the predicted candidate
entity robustly, appends a summary JSON line to `$QAIR_ROOT/results/external_llm_eval.jsonl`,
and writes per-example predictions atomically.

Usage:
    python scripts/eval_qwen_prosqa.py --model_id Qwen/Qwen2.5-0.5B-Instruct --mode cot
    python scripts/eval_qwen_prosqa.py --model_id Qwen/Qwen2.5-1.5B-Instruct --mode zero_shot --max_examples 20
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from qair.config import load_config
from qair.data.download import DEFAULT_CONFIG, download, raw_file
from qair.data.preprocess import QUESTION_RE
from qair.eval import fewer_parents_rule, parent_counts, subset_acc
from qair.paths import REPO_ROOT, resolve_paths
from qair.utils.logging import append_jsonl

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ANSWER_LINE_RE = re.compile(r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)", re.IGNORECASE)


def _slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def load_prosqa_test(test_json: Path | None = None) -> tuple[list[dict[str, Any]], Path]:
    """Load and parse `prosqa_test.json`, matching `src/qair/eval.py` rule metadata."""
    if test_json is not None:
        path = Path(test_json).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"ProsQA test JSON not found: {path}")
    else:
        cfg = load_config(DEFAULT_CONFIG)
        paths = resolve_paths(cfg.paths)
        raw_dir = paths.raw / cfg.data.name
        download(cfg.data, raw_dir)
        path = raw_file(raw_dir, cfg.data.name, "test")

    raw_records = json.loads(path.read_text(encoding="utf-8"))
    examples: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_records):
        sym = rec["idx_to_symbol"]
        entity = sym[rec["root"]]
        target = sym[rec["target"]]
        neg_target = sym[rec["neg_target"]]
        match = QUESTION_RE.search(rec["question"])
        if match is None:
            raise ValueError(f"record {idx}: question does not end with 'Is X a A or B?': {rec['question']!r}")
        q_entity, option_a, option_b = match.groups()
        if q_entity != entity:
            raise ValueError(f"record {idx}: entity mismatch ({q_entity!r} != {entity!r})")
        if {option_a, option_b} != {target, neg_target}:
            raise ValueError(
                f"record {idx}: options ({option_a!r}, {option_b!r}) != {{{target!r}, {neg_target!r}}}"
            )
        parents_target, parents_neg = parent_counts(rec)
        examples.append({
            "idx": idx,
            "question": rec["question"],
            "entity": entity,
            "option_a": option_a,
            "option_b": option_b,
            "target": target,
            "neg_target": neg_target,
            "n_steps": len(rec["steps"]),
            "n_nodes": len(sym),
            "n_edges": len(rec["edges"]),
            "parents_target": parents_target,
            "parents_neg": parents_neg,
            "rule_correct": fewer_parents_rule(rec),
        })
    return examples, path


def _whole_word_positions(text: str, option_a: str, option_b: str) -> list[tuple[int, str]]:
    """Return sorted (start_pos, canonical_option) for whole-word matches of either candidate."""
    found: list[tuple[int, str]] = []
    for opt in (option_a, option_b):
        for m in re.finditer(rf"\b{re.escape(opt)}\b", text, re.IGNORECASE):
            found.append((m.start(), opt))
    found.sort(key=lambda pair: pair[0])
    return found


def extract_candidate(response: str, option_a: str, option_b: str, entity: str = "") -> str | None:
    """Extract the predicted candidate concept (`option_a` or `option_b`) from LLM output.

    Priority:
      1. Last `Final Answer: ...` / `Answer: ...` line (prefer `is a <cand>`, else last match).
      2. Last `is a <cand>` phrase anywhere in the response.
      3. Bottom-up scan of non-empty lines for the first line mentioning exactly one candidate.
      4. Last whole-word mention of either candidate anywhere in the response; else None.
    """
    del entity  # kept in signature for caller convenience and future tie-breaking
    if not response or not response.strip():
        return None

    is_a_re = re.compile(
        rf"\bis\s+a\s+({re.escape(option_a)}|{re.escape(option_b)})\b", re.IGNORECASE
    )
    opt_lookup = {option_a.lower(): option_a, option_b.lower(): option_b}

    # Priority 1: explicit Answer / Final Answer marker (take the last one)
    ans_matches = list(ANSWER_LINE_RE.finditer(response))
    if ans_matches:
        tail = ans_matches[-1].group(1)
        tail_matches = _whole_word_positions(tail, option_a, option_b)
        if len({opt for _, opt in tail_matches}) == 1:
            return tail_matches[0][1]
        if tail_matches:
            is_a_tail = list(is_a_re.finditer(tail))
            if is_a_tail:
                return opt_lookup[is_a_tail[-1].group(1).lower()]
            return tail_matches[-1][1]

    # Priority 2: last "is a <candidate>" phrase
    is_a_all = list(is_a_re.finditer(response))
    if is_a_all:
        return opt_lookup[is_a_all[-1].group(1).lower()]

    # Priority 3: bottom-up line scan for unambiguous single-candidate mention
    for line in reversed(response.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        line_matches = _whole_word_positions(stripped, option_a, option_b)
        unique = {opt for _, opt in line_matches}
        if len(unique) == 1:
            return next(iter(unique))

    # Priority 4: last whole-word mention anywhere in response
    all_matches = _whole_word_positions(response, option_a, option_b)
    if all_matches:
        return all_matches[-1][1]
    return None


def build_messages(example: dict[str, Any], mode: str) -> list[dict[str, str]]:
    """Build chat messages for `zero_shot` or `cot` ProsQA evaluation."""
    question = example["question"]
    opt_a, opt_b = example["option_a"], example["option_b"]
    if mode == "zero_shot":
        return [
            {
                "role": "system",
                "content": (
                    "You solve deductive graph-reasoning questions. Reply ONLY with "
                    "'Final Answer: <concept>' where <concept> is one of the two given options."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{question}\n\n"
                    f"Choose strictly between '{opt_a}' and '{opt_b}'. "
                    "Do not explain. Output format:\nFinal Answer: <concept>"
                ),
            },
        ]
    if mode == "cot":
        return [
            {
                "role": "system",
                "content": (
                    "You solve deductive graph-reasoning questions accurately. "
                    "Think briefly step by step by tracing the 'is a' facts from the queried entity, "
                    "then finish on a new line with 'Final Answer: <concept>'."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{question}\n\n"
                    f"Choose strictly between '{opt_a}' and '{opt_b}'. "
                    "Show brief reasoning, then end with:\nFinal Answer: <concept>"
                ),
            },
        ]
    raise ValueError(f"Unsupported mode {mode!r} (expected 'zero_shot' or 'cot')")


def format_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Render chat prompt using the tokenizer's template, with a plain-text fallback."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\n\nASSISTANT:"


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _load_model_and_tokenizer(
    model_id: str,
    dtype_name: str,
    hf_cache: Path | None,
) -> tuple[Any, Any, torch.device, torch.dtype]:
    """Lazy-import `transformers` and load model + tokenizer for greedy evaluation."""
    if hf_cache is not None:
        hf_cache = Path(hf_cache).expanduser().resolve()
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_cache)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required to run LLM evaluation. "
            "Install with: pip install transformers accelerate"
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _resolve_dtype(dtype_name, device)
    print(f"Loading {model_id} on {device} (dtype={dtype}) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer, device, dtype


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute ProsQA metrics mirroring `src/qair/eval.py` (including `acc_rule_wrong`)."""
    if not rows:
        return {"n": 0, "acc": None, "rule_acc": None, "n_rule_wrong": 0, "acc_rule_wrong": None}
    rule_wrong = [r for r in rows if r["rule_correct"] == 0.0]
    rule_tie = [r for r in rows if r["rule_correct"] == 0.5]
    steps_groups: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        steps_groups.setdefault(r["n_steps"], []).append(r)
    by_steps = {
        str(k): {"n": len(v), "acc": statistics.fmean(r["correct"] for r in v)}
        for k, v in sorted(steps_groups.items())
    }
    return {
        "n": len(rows),
        "acc": statistics.fmean(r["correct"] for r in rows),
        "rule_acc": statistics.fmean(r["rule_correct"] for r in rows),
        "n_rule_wrong": len(rule_wrong),
        "acc_rule_wrong": subset_acc(rule_wrong),
        "n_rule_tie": len(rule_tie),
        "acc_rule_tie": subset_acc(rule_tie),
        "n_rule_not_right": len(rule_wrong) + len(rule_tie),
        "acc_rule_not_right": subset_acc(rule_wrong + rule_tie),
        "parse_rate": statistics.fmean(r["parsed"] for r in rows),
        "by_steps": by_steps,
    }


def _atomic_write_jsonl(rows: list[dict[str, Any]], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.2f}%"


def _print_summary(record: dict[str, Any], preds_path: Path, ledger_path: Path) -> None:
    print(f"\n=== External LLM Eval: {record['model_id']} (mode={record['mode']}) ===")
    print(
        f"device={record['device']} | dtype={record['dtype']} | "
        f"max_new_tokens={record['max_new_tokens']} | elapsed={record['elapsed_s']:.1f}s"
    )
    for label, key in (
        ("overall (all hops)", "overall"),
        ("test_3_4 (in-dist)", "test_3_4"),
        ("test_ood_5_6 (OOD)", "test_ood_5_6"),
    ):
        m = record["metrics"][key]
        if m["n"] == 0:
            continue
        print(
            f"  {label:<20s} n={m['n']:>3d} | acc={_fmt_pct(m['acc']):>7s} | "
            f"rule_wrong={_fmt_pct(m['acc_rule_wrong']):>7s} (n={m['n_rule_wrong']:>2d}) | "
            f"rule_acc={_fmt_pct(m['rule_acc']):>7s} | parse={_fmt_pct(m['parse_rate']):>7s}"
        )
    print(f"predictions -> {preds_path}")
    print(f"summary     -> {ledger_path}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model_id", default=DEFAULT_MODEL_ID, help=f"HuggingFace model ID (default: {DEFAULT_MODEL_ID})")
    p.add_argument("--mode", choices=("zero_shot", "cot"), default="cot", help="Prompting mode (default: cot)")
    p.add_argument("--batch_size", type=int, default=8, help="Batch size for greedy decoding (default: 8)")
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=None,
        help="Max generated tokens per prompt (default: 32 for zero_shot, 512 for cot)",
    )
    p.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
        help="Model precision (default: auto -> bfloat16/float16 on CUDA, float32 on CPU)",
    )
    p.add_argument("--max_examples", type=int, default=None, help="Optional cap on test examples for smoke testing")
    p.add_argument("--test_json", type=Path, default=None, help="Optional path to prosqa_test.json (default: QAIR_ROOT/raw/prosqa)")
    p.add_argument("--output_dir", type=Path, default=None, help="Directory for output JSONL files (default: QAIR_ROOT/results)")
    p.add_argument("--hf_cache", type=Path, default=None, help="Optional HF_HOME cache directory")
    return p


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.batch_size < 1:
        raise ValueError(f"--batch_size must be >= 1, got {args.batch_size}")

    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else (32 if args.mode == "zero_shot" else 512)
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else resolve_paths().results
    output_dir.mkdir(parents=True, exist_ok=True)

    examples, test_path = load_prosqa_test(args.test_json)
    if args.max_examples is not None:
        examples = examples[: max(0, args.max_examples)]
    if not examples:
        raise SystemExit("No test examples selected.")
    print(f"Loaded {len(examples)} ProsQA test examples from {test_path}", flush=True)

    model, tokenizer, device, dtype = _load_model_and_tokenizer(args.model_id, args.dtype, args.hf_cache)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    n_total = len(examples)

    for start in range(0, n_total, args.batch_size):
        batch = examples[start : start + args.batch_size]
        prompts = [format_prompt(tokenizer, build_messages(ex, args.mode)) for ex in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen[:, prompt_len:]
        responses = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        for ex, resp in zip(batch, responses):
            pred = extract_candidate(resp, ex["option_a"], ex["option_b"], ex["entity"])
            parsed = pred is not None
            correct = int(pred == ex["target"]) if parsed else 0
            rows.append({
                "idx": ex["idx"],
                "n_steps": ex["n_steps"],
                "n_nodes": ex["n_nodes"],
                "n_edges": ex["n_edges"],
                "option_a": ex["option_a"],
                "option_b": ex["option_b"],
                "target": ex["target"],
                "pred": pred,
                "parsed": int(parsed),
                "correct": correct,
                "parents_target": ex["parents_target"],
                "parents_neg": ex["parents_neg"],
                "rule_correct": ex["rule_correct"],
                "response": resp.strip(),
            })
        done = min(start + len(batch), n_total)
        if done == n_total or done % max(args.batch_size * 4, 32) == 0:
            elapsed = time.perf_counter() - t0
            running_acc = statistics.fmean(r["correct"] for r in rows) * 100.0
            print(f"  [{done:>3d}/{n_total}] running acc={running_acc:.1f}% ({elapsed:.1f}s)", flush=True)

    elapsed_s = time.perf_counter() - t0
    rows_3_4 = [r for r in rows if r["n_steps"] in (3, 4)]
    rows_5_6 = [r for r in rows if r["n_steps"] in (5, 6)]
    metrics = {
        "overall": compute_metrics(rows),
        "test_3_4": compute_metrics(rows_3_4),
        "test_ood_5_6": compute_metrics(rows_5_6),
    }

    slug = _slugify(args.model_id)
    preds_path = output_dir / f"external_llm_preds_{slug}_{args.mode}.jsonl"
    ledger_path = output_dir / "external_llm_eval.jsonl"
    _atomic_write_jsonl(rows, preds_path)

    record = {
        "model_id": args.model_id,
        "mode": args.mode,
        "n_examples": len(rows),
        "test_json": str(test_path),
        "device": str(device),
        "dtype": str(dtype),
        "batch_size": args.batch_size,
        "max_new_tokens": max_new_tokens,
        "elapsed_s": round(elapsed_s, 2),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "preds_file": preds_path.name,
        "metrics": metrics,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    append_jsonl(ledger_path, record)
    _print_summary(record, preds_path, ledger_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
