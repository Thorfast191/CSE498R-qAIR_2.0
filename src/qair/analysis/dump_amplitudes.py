"""Eval-only amplitude, attention, and interference extractor (CLAUDE.md section 9).

Loads a run's checkpoint (`best.pt` or `last.pt`), runs an exact instrumented forward
pass over the requested evaluation splits (never modifying training or config hashes),
and saves compact artifacts to `$QAIR_ROOT/amplitudes/<run_name>/`:

  - `<block>.pt`            weights_only=True dict with complex64 amplitudes (Q1/A8),
                            attention weights (A5), Pauli readouts, hidden states,
                            token embeddings, logits, and `rule_wrong` indices.
  - `<block>_summary.npz`   compressed NumPy arrays for quick offline plotting / Phase 6.
  - `manifest.json`         block metadata, metrics, and exact file sizes in bytes.

Usage:
    python -m qair.analysis.dump_amplitudes configs/experiments/Q1_circuit.yaml seed=0 \\
        [--splits valid test] [--ckpt auto|best|last] [--batch-size N] [--max-examples N]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from qair.config import Config, config_hash, load_config
from qair.data.dataset import ProsQADataset, collate
from qair.eval import fewer_parents_rule, parent_counts, restricted_collapse, subset_acc
from qair.layers.collapse import collapse_top1
from qair.layers.quantum_block import InterferenceAttention, coherent_mix, incoherent_populations
from qair.models.registry import build_model
from qair.models.softmax_gpt import SoftmaxAttention
from qair.paths import Paths, resolve_paths
from qair.train import build_datasets, pick_device
from qair.utils.ckpt import load_checkpoint


def _resolve_checkpoint(run_dir: Path, ckpt_choice: str) -> Path:
    """Resolve `auto|best|last` to an existing checkpoint file path."""
    if ckpt_choice == "best":
        path = run_dir / "best.pt"
        if not path.exists():
            raise SystemExit(f"no best.pt checkpoint at {path}")
        return path
    if ckpt_choice == "last":
        path = run_dir / "last.pt"
        if not path.exists():
            raise SystemExit(f"no last.pt checkpoint at {path}")
        return path
    if ckpt_choice == "auto":
        for name in ("best.pt", "last.pt"):
            candidate = run_dir / name
            if candidate.exists():
                return candidate
        raise SystemExit(f"no best.pt or last.pt checkpoint in {run_dir}; train the run first")
    raise ValueError(f"unknown --ckpt {ckpt_choice!r} (expected 'auto', 'best', or 'last')")


def _entropy_frac(log_p: torch.Tensor, causal: bool = True) -> torch.Tensor:
    """Normalised attention entropy per (B, H, T): 1 = uniform, 0 = one-hot."""
    T = log_p.shape[-1]
    if T <= 1:
        return torch.zeros(log_p.shape[:-1], device=log_p.device, dtype=torch.float32)
    p = log_p.exp()
    ent = -(p * log_p.clamp_min(-1e4)).sum(-1)
    if causal:
        keys = torch.arange(1, T + 1, device=log_p.device, dtype=torch.float32)
        denom = keys.log().clamp_min(1.0)
        frac = ent / denom
        frac[..., 0] = 0.0
        return frac
    return ent / math.log(T)


def _pad_last(tensor: torch.Tensor, target_len: int, value: float = 0.0) -> torch.Tensor:
    """Right-pad the last dimension of `tensor` to `target_len`."""
    pad = target_len - tensor.shape[-1]
    if pad <= 0:
        return tensor
    return F.pad(tensor, (0, pad), value=value)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _atomic_torch_save(obj: dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_npz_save(arrays: dict[str, np.ndarray], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".tmp.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_json_save(data: dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _layer_forward_capture(
    block: nn.Module,
    h: torch.Tensor,
    concept_pos: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run one transformer block in eval mode and capture answer-position diagnostics."""
    b_idx = torch.arange(h.shape[0], device=h.device)
    attn = block.attn
    h_in = block.ln1(h)
    rec: dict[str, Any] = {
        "hidden_pre_attn_ans": h_in[b_idx, concept_pos].detach().to(dtype=torch.float16).cpu(),
    }

    if isinstance(attn, InterferenceAttention):
        B, T, D = h_in.shape
        with torch.autocast(device_type=h_in.device.type, enabled=False):
            x_f = h_in.float()
            psi = attn.encode(x_f)                                  # (B, T, H, dh) complex64
            q, k, v = (g(psi).transpose(1, 2) for g in (attn.Uq, attn.Uk, attn.Uv))  # (B, H, T, dh)
            a = q @ k.conj().transpose(-1, -2)                      # (B, H, T, T) complex64
            mask = torch.ones(T, T, dtype=torch.bool, device=x_f.device)
            if attn.causal:
                mask = mask.tril()
            c, log_p = attn.coefficients(a, mask)
            phi = coherent_mix(c, v)                                # (B, H, T, dh) complex64
            if attn.mixing == "incoherent":
                populations = incoherent_populations(c, v)
                out_for_reim = None
            else:
                out_for_reim = collapse_top1(phi) if attn.early_collapse else phi
                populations = out_for_reim.real ** 2 + out_for_reim.imag ** 2

            if attn.readout == "pauli":
                pauli_full = attn.pauli_features(populations)
                attn_out = attn.measure(pauli_full)
                rec["pauli_ans"] = pauli_full[b_idx, concept_pos].detach().to(dtype=torch.float16).cpu()
            else:
                assert out_for_reim is not None
                out_flat = out_for_reim.transpose(1, 2).reshape(B, T, D)
                attn_out = attn.measure(torch.cat([out_flat.real, out_flat.imag], -1))

            # Answer-position states (complex64)
            psi_ans = psi[b_idx, concept_pos]                       # (B, H, dh)
            q_ans = q[b_idx, :, concept_pos]                        # (B, H, dh)
            k_ans = k[b_idx, :, concept_pos]                        # (B, H, dh)
            v_ans = v[b_idx, :, concept_pos]                        # (B, H, dh)
            phi_ans = phi[b_idx, :, concept_pos]                    # (B, H, dh)
            c_ans = c[b_idx, :, concept_pos, :]                     # (B, H, T)
            p_ans = log_p.exp()[b_idx, :, concept_pos, :]           # (B, H, T)

            # Norms & CLAUDE.md §9 cancellation ratio: 1 - ||sum c_ij v_j|| / sum |c_ij| ||v_j||
            norm2_all = populations.sum(-1)                         # (B, H, T)
            norm2_ans = norm2_all[b_idx, :, concept_pos]            # (B, H)
            coh_norm2_ans = (phi_ans.real ** 2 + phi_ans.imag ** 2).sum(-1)
            coh_norm_ans = torch.sqrt(coh_norm2_ans.clamp_min(0.0))
            v_norm = torch.sqrt((v.real ** 2 + v.imag ** 2).sum(-1).clamp_min(0.0))  # (B, H, T)
            c_abs = (
                torch.sqrt((c_ans.real ** 2 + c_ans.imag ** 2).clamp_min(0.0))
                if c_ans.is_complex()
                else c_ans.abs()
            )
            incoh_sum = (c_abs * v_norm).sum(-1)                    # (B, H)
            cancellation_ratio_ans = 1.0 - coh_norm_ans / incoh_sum.clamp_min(1e-12)

            # Entropy (at answer position + sequence-wide masked sums matching record_stats)
            ent_frac_all = _entropy_frac(log_p, causal=attn.causal)
            ent_frac_ans = ent_frac_all[b_idx, :, concept_pos]
            m_f = valid_mask.to(dtype=torch.float32)
            if attn.causal and T > 1:
                m_ent = m_f[:, None, 1:]
                seq_ent_num = (ent_frac_all[..., 1:] * m_ent).sum((0, 2))
                seq_ent_den = m_ent.sum((0, 2))
            else:
                m_ent = m_f[:, None, :]
                seq_ent_num = (ent_frac_all * m_ent).sum((0, 2))
                seq_ent_den = m_ent.sum((0, 2))
            m_n2 = m_f[:, None, :]
            seq_norm2_num = (norm2_all * m_n2).sum((0, 2))
            seq_norm2_den = m_n2.sum((0, 2))

            c_dtype = torch.complex64 if c_ans.is_complex() else torch.float16
            rec.update({
                "kind": "interference",
                "psi": psi_ans.detach().to(dtype=torch.complex64).cpu(),
                "q": q_ans.detach().to(dtype=torch.complex64).cpu(),
                "k": k_ans.detach().to(dtype=torch.complex64).cpu(),
                "v": v_ans.detach().to(dtype=torch.complex64).cpu(),
                "phi": phi_ans.detach().to(dtype=torch.complex64).cpu(),
                "c_ans": c_ans.detach().to(dtype=c_dtype).cpu(),
                "p_ans": p_ans.detach().to(dtype=torch.float16).cpu(),
                "norm2_ans": norm2_ans.detach().to(dtype=torch.float32).cpu(),
                "coh_norm2_ans": coh_norm2_ans.detach().to(dtype=torch.float32).cpu(),
                "cancellation_ratio_ans": cancellation_ratio_ans.detach().to(dtype=torch.float32).cpu(),
                "entropy_frac_ans": ent_frac_ans.detach().to(dtype=torch.float32).cpu(),
                "_seq_ent_num": seq_ent_num.detach().cpu(),
                "_seq_ent_den": seq_ent_den.detach().cpu(),
                "_seq_norm2_num": seq_norm2_num.detach().cpu(),
                "_seq_norm2_den": seq_norm2_den.detach().cpu(),
            })
        attn_out = attn_out.to(dtype=h.dtype)

    elif isinstance(attn, SoftmaxAttention):
        B, T, _ = h_in.shape
        q, k, v = attn.qkv(h_in).view(B, T, 3, attn.n_heads, attn.d_head).permute(2, 0, 3, 1, 4)
        q_scaled = q * attn.temperature().view(1, -1, 1, 1).to(q.dtype)
        scores = (q_scaled.float() @ k.float().transpose(-1, -2)) / math.sqrt(attn.d_head)
        mask = torch.ones(T, T, dtype=torch.bool, device=h_in.device).tril()
        log_p = torch.log_softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        weights = log_p.exp()
        ent_frac_all = _entropy_frac(log_p, causal=True)
        # Exact residual propagation using SoftmaxAttention itself.
        attn_out = attn(h_in)
        rec.update({
            "kind": "softmax",
            "attn_weights_ans": weights[b_idx, :, concept_pos, :].detach().to(dtype=torch.float16).cpu(),
            "entropy_frac_ans": ent_frac_all[b_idx, :, concept_pos].detach().to(dtype=torch.float32).cpu(),
        })
    else:
        raise TypeError(f"Unsupported attention module {type(attn).__name__}")

    rec["hidden_post_attn_ans"] = attn_out[b_idx, concept_pos].detach().to(dtype=torch.float16).cpu()
    h = h + block.drop(attn_out)
    h = h + block.drop(block.mlp(block.ln2(h)))
    rec["hidden_post_block_ans"] = h[b_idx, concept_pos].detach().to(dtype=torch.float16).cpu()
    return h, rec


@torch.no_grad()
def capture_block(
    model: nn.Module,
    dataset: ProsQADataset,
    device: torch.device,
    *,
    block_name: str,
    cfg: Config,
    ckpt_path: Path,
    ckpt_meta: dict[str, Any],
    batch_size: int = 32,
    max_examples: int | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run an eval-only instrumented pass on `dataset` and assemble `.pt` + `.npz` payloads."""
    if model.input_slots != 1:
        raise ValueError("dump_amplitudes supports input_slots=1 (ProsQA text/symbolic) models only")
    if dataset.fmt != "no_cot":
        raise ValueError(f"dump_amplitudes expects fmt='no_cot', got {dataset.fmt!r}")

    tok = dataset.tokenizer
    n_total = len(dataset) if max_examples is None else min(len(dataset), max_examples)
    if n_total == 0:
        raise ValueError(f"dataset block {block_name!r} is empty")
    t_max = max(len(dataset.encoded[i].seq) - 1 for i in range(n_total))
    n_layers = len(model.blocks)

    was_training = model.training
    model.eval()
    try:
        # Gate matrices & head parameters (computed once per layer, never duplicated per example)
        layer_static: list[dict[str, Any]] = []
        for blk in model.blocks:
            attn = blk.attn
            if isinstance(attn, InterferenceAttention):
                with torch.autocast(device_type=device.type, enabled=False):
                    layer_static.append({
                        "kind": "interference",
                        "beta": attn.sharpness().detach().float().cpu(),
                        "U_q": attn.Uq.matrix().detach().to(dtype=torch.complex64).cpu(),
                        "U_k": attn.Uk.matrix().detach().to(dtype=torch.complex64).cpu(),
                        "U_v": attn.Uv.matrix().detach().to(dtype=torch.complex64).cpu(),
                    })
            elif isinstance(attn, SoftmaxAttention):
                layer_static.append({
                    "kind": "softmax",
                    "temperature": attn.temperature().detach().float().cpu(),
                })
            else:
                raise TypeError(f"Unsupported attention module {type(attn).__name__}")

        per_layer_lists: list[dict[str, list[torch.Tensor]]] = [{} for _ in range(n_layers)]
        seq_stat_acc: list[dict[str, torch.Tensor]] = [{} for _ in range(n_layers)]

        hidden_final_list: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        two_list: list[torch.Tensor] = []
        options_list: list[torch.Tensor] = []
        label_list: list[torch.Tensor] = []
        pred_list: list[torch.Tensor] = []
        correct_list: list[torch.Tensor] = []
        p_gold_list: list[torch.Tensor] = []
        input_ids_list: list[torch.Tensor] = []
        lengths_list: list[torch.Tensor] = []
        concept_pos_list: list[torch.Tensor] = []

        idx_vals: list[int] = []
        n_steps_vals: list[int] = []
        n_nodes_vals: list[int] = []
        n_edges_vals: list[int] = []
        p_tgt_vals: list[int] = []
        p_neg_vals: list[int] = []
        rule_vals: list[float] = []

        for start in range(0, n_total, batch_size):
            index = list(range(start, min(start + batch_size, n_total)))
            items = [dataset[i] for i in index]
            batch = collate(items, tok.pad_id)
            input_ids = batch["input_ids"].to(device)
            options = batch["options"].to(device)
            labels = batch["label"].to(device)
            layouts = [dataset.encoded[i] for i in index]
            records = [dataset.records[i] for i in index]
            cp = torch.tensor([e.prompt_len + e.answer_concept for e in layouts], dtype=torch.long, device=device)
            valid_mask = input_ids != tok.pad_id

            B, T = input_ids.shape
            h = model.drop(model.tok(input_ids) + model.pos(torch.arange(T, device=device)))
            for layer_idx, blk in enumerate(model.blocks):
                h, rec = _layer_forward_capture(blk, h, cp, valid_mask)
                bucket = per_layer_lists[layer_idx]
                for key, val in rec.items():
                    if key == "kind":
                        continue
                    if key.startswith("_seq_"):
                        acc = seq_stat_acc[layer_idx]
                        acc[key] = acc[key] + val if key in acc else val.clone()
                        continue
                    if key in ("c_ans", "p_ans", "attn_weights_ans"):
                        val = _pad_last(val, t_max, value=0.0)
                    bucket.setdefault(key, []).append(val)

            h_final = model.ln_f(h)
            logp = model.head(h_final)
            b_idx = torch.arange(B, device=device)
            ans_logp = logp[b_idx, cp]
            two = restricted_collapse(ans_logp, options)
            pred = two.argmax(-1)
            corr = pred == labels
            p_gold = two.exp()[b_idx, labels]

            hidden_final_list.append(h_final[b_idx, cp].detach().to(dtype=torch.float16).cpu())
            logits_list.append(ans_logp.detach().float().cpu())
            two_list.append(two.detach().float().cpu())
            options_list.append(options.detach().cpu())
            label_list.append(labels.detach().cpu())
            pred_list.append(pred.detach().cpu())
            correct_list.append(corr.detach().cpu())
            p_gold_list.append(p_gold.detach().float().cpu())
            input_ids_list.append(_pad_last(input_ids.detach().cpu(), t_max, value=tok.pad_id))
            lengths_list.append(batch["lengths"].detach().cpu())
            concept_pos_list.append(cp.detach().cpu())

            for record in records:
                pt, pn = parent_counts(record["graph"])
                idx_vals.append(int(record["idx"]))
                n_steps_vals.append(int(record["meta"]["n_steps"]))
                n_nodes_vals.append(int(record["meta"]["n_nodes"]))
                n_edges_vals.append(int(record["meta"]["n_edges"]))
                p_tgt_vals.append(int(pt))
                p_neg_vals.append(int(pn))
                rule_vals.append(float(fewer_parents_rule(record["graph"])))
    finally:
        model.train(was_training)

    layers_out: list[dict[str, Any]] = []
    for layer_idx in range(n_layers):
        layer_dict: dict[str, Any] = dict(layer_static[layer_idx])
        for key, chunks in per_layer_lists[layer_idx].items():
            layer_dict[key] = torch.cat(chunks, dim=0)
        acc = seq_stat_acc[layer_idx]
        if "_seq_ent_num" in acc:
            layer_dict["record_stats"] = {
                "entropy_frac": (acc["_seq_ent_num"] / acc["_seq_ent_den"].clamp_min(1.0)).float(),
                "norm2": (acc["_seq_norm2_num"] / acc["_seq_norm2_den"].clamp_min(1.0)).float(),
            }
        layers_out.append(layer_dict)

    rule_t = torch.tensor(rule_vals, dtype=torch.float32)
    correct_t = torch.cat(correct_list, dim=0)
    rule_wrong_indices = torch.nonzero(rule_t == 0.0, as_tuple=False).squeeze(-1).to(torch.long)
    rule_tie_indices = torch.nonzero(rule_t == 0.5, as_tuple=False).squeeze(-1).to(torch.long)
    rule_right_indices = torch.nonzero(rule_t == 1.0, as_tuple=False).squeeze(-1).to(torch.long)

    rows_for_acc = [{"correct": float(c)} for c in correct_t.tolist()]
    rw_rows = [rows_for_acc[i] for i in rule_wrong_indices.tolist()]
    rt_rows = [rows_for_acc[i] for i in rule_tie_indices.tolist()]
    acc = float(correct_t.float().mean().item())
    acc_rw = subset_acc(rw_rows)
    acc_rt = subset_acc(rt_rows)
    rule_acc = float(rule_t.mean().item())

    meta: dict[str, Any] = {
        "run_name": cfg.run_name,
        "exp_id": cfg.exp_id,
        "seed": cfg.seed,
        "config_hash": config_hash(cfg),
        "ckpt_name": ckpt_path.name,
        "step": int(ckpt_meta.get("step", -1)),
        "epoch": int(ckpt_meta.get("epoch", -1)),
        "block": block_name,
        "n": n_total,
        "t_max": t_max,
        "model_name": cfg.model.name,
        "mixing": cfg.model.mixing if cfg.model.name == "quantum_gpt" else None,
        "n_layers": n_layers,
        "n_heads": cfg.model.n_heads,
        "d_head": cfg.model.d_head,
        "d_model": cfg.model.d_model,
        "acc": acc,
        "rule_acc": rule_acc,
        "n_rule_wrong": int(rule_wrong_indices.numel()),
        "acc_rule_wrong": acc_rw,
        "n_rule_tie": int(rule_tie_indices.numel()),
        "acc_rule_tie": acc_rt,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    payload: dict[str, Any] = {
        "meta": meta,
        "vocab": list(tok.itos),
        "tok_embeddings": model.tok.weight.detach().float().cpu(),
        "hidden_final_ans": torch.cat(hidden_final_list, dim=0),
        "logits_ans": torch.cat(logits_list, dim=0),
        "two_cand_logp": torch.cat(two_list, dim=0),
        "options": torch.cat(options_list, dim=0),
        "label": torch.cat(label_list, dim=0),
        "pred": torch.cat(pred_list, dim=0),
        "correct": correct_t,
        "p_gold": torch.cat(p_gold_list, dim=0),
        "idx": torch.tensor(idx_vals, dtype=torch.long),
        "n_steps": torch.tensor(n_steps_vals, dtype=torch.long),
        "n_nodes": torch.tensor(n_nodes_vals, dtype=torch.long),
        "n_edges": torch.tensor(n_edges_vals, dtype=torch.long),
        "parents_target": torch.tensor(p_tgt_vals, dtype=torch.long),
        "parents_neg": torch.tensor(p_neg_vals, dtype=torch.long),
        "rule_correct": rule_t,
        "rule_wrong_indices": rule_wrong_indices,
        "rule_tie_indices": rule_tie_indices,
        "rule_right_indices": rule_right_indices,
        "input_ids": torch.cat(input_ids_list, dim=0),
        "lengths": torch.cat(lengths_list, dim=0),
        "concept_pos": torch.cat(concept_pos_list, dim=0),
        "layers": layers_out,
    }

    summary_npz: dict[str, np.ndarray] = {
        "idx": payload["idx"].numpy(),
        "n_steps": payload["n_steps"].numpy(),
        "n_nodes": payload["n_nodes"].numpy(),
        "n_edges": payload["n_edges"].numpy(),
        "label": payload["label"].numpy(),
        "pred": payload["pred"].numpy(),
        "correct": payload["correct"].numpy(),
        "p_gold": payload["p_gold"].numpy(),
        "rule_correct": payload["rule_correct"].numpy(),
        "rule_wrong_indices": rule_wrong_indices.numpy(),
        "rule_tie_indices": rule_tie_indices.numpy(),
        "rule_right_indices": rule_right_indices.numpy(),
        "two_cand_logp": payload["two_cand_logp"].numpy(),
    }
    for i, layer_d in enumerate(layers_out):
        summary_npz[f"l{i}_entropy_frac_ans"] = layer_d["entropy_frac_ans"].numpy()
        if layer_d["kind"] == "interference":
            summary_npz[f"l{i}_beta"] = layer_d["beta"].numpy()
            summary_npz[f"l{i}_norm2_ans"] = layer_d["norm2_ans"].numpy()
            summary_npz[f"l{i}_coh_norm2_ans"] = layer_d["coh_norm2_ans"].numpy()
            summary_npz[f"l{i}_cancellation_ratio_ans"] = layer_d["cancellation_ratio_ans"].numpy()
        else:
            summary_npz[f"l{i}_temperature"] = layer_d["temperature"].numpy()

    return payload, summary_npz


def dump_run_amplitudes(
    cfg: Config,
    paths: Paths | None = None,
    *,
    splits: tuple[str, ...] = ("valid", "test"),
    ckpt_choice: str = "auto",
    batch_size: int | None = None,
    max_examples: int | None = None,
) -> Path:
    """Dump amplitudes/interference diagnostics for one run into `$QAIR_ROOT/amplitudes/<run_name>/`."""
    paths = paths or resolve_paths(cfg.paths)
    device = pick_device()
    run_dir = paths.run_dir(cfg.run_name)
    ckpt_path = _resolve_checkpoint(run_dir, ckpt_choice)
    out_dir = paths.amplitudes_dir(cfg.run_name)
    before_bytes = _dir_size_bytes(out_dir)

    data = build_datasets(cfg, paths)
    model = build_model(cfg.model, len(data.tokenizer.itos)).to(device)
    ckpt = load_checkpoint(ckpt_path)
    model.load_state_dict(ckpt["model"])

    bs = batch_size or min(cfg.eval.batch_size, 32)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"amplitudes dump: {cfg.run_name} | ckpt={ckpt_path.name} (step={ckpt.get('step')}, epoch={ckpt.get('epoch')}) "
          f"| device={device} | batch_size={bs} | dir_before={before_bytes / 1e6:.2f} MB")

    manifest_blocks: dict[str, Any] = {}
    for split in splits:
        for block_name, dataset in data.blocks(split):
            payload, summary_npz = capture_block(
                model,
                dataset,
                device,
                block_name=block_name,
                cfg=cfg,
                ckpt_path=ckpt_path,
                ckpt_meta=ckpt,
                batch_size=bs,
                max_examples=max_examples,
            )
            pt_path = out_dir / f"{block_name}.pt"
            npz_path = out_dir / f"{block_name}_summary.npz"
            _atomic_torch_save(payload, pt_path)
            _atomic_npz_save(summary_npz, npz_path)
            pt_bytes, npz_bytes = pt_path.stat().st_size, npz_path.stat().st_size
            m = payload["meta"]
            rw_str = "n/a" if m["acc_rule_wrong"] is None else f"{m['acc_rule_wrong']:.4f}"
            print(f"  [{block_name}] n={m['n']} acc={m['acc']:.4f} acc_rule_wrong={rw_str} (n={m['n_rule_wrong']}) "
                  f"| {pt_path.name}: {pt_bytes / 1e6:.2f} MB | {npz_path.name}: {npz_bytes / 1e6:.2f} MB")
            manifest_blocks[block_name] = {
                "n": m["n"],
                "t_max": m["t_max"],
                "acc": m["acc"],
                "rule_acc": m["rule_acc"],
                "n_rule_wrong": m["n_rule_wrong"],
                "acc_rule_wrong": m["acc_rule_wrong"],
                "pt_file": pt_path.name,
                "pt_bytes": pt_bytes,
                "npz_file": npz_path.name,
                "npz_bytes": npz_bytes,
            }

    manifest = {
        "run_name": cfg.run_name,
        "exp_id": cfg.exp_id,
        "seed": cfg.seed,
        "config_hash": config_hash(cfg),
        "model_name": cfg.model.name,
        "mixing": cfg.model.mixing if cfg.model.name == "quantum_gpt" else None,
        "ckpt_name": ckpt_path.name,
        "step": int(ckpt.get("step", -1)),
        "epoch": int(ckpt.get("epoch", -1)),
        "device": str(device),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "blocks": manifest_blocks,
    }
    manifest_path = out_dir / "manifest.json"
    _atomic_json_save(manifest, manifest_path)
    after_bytes = _dir_size_bytes(out_dir)
    free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
    print(f"saved -> {out_dir} | total={after_bytes / 1e6:.2f} MB (delta={(after_bytes - before_bytes) / 1e6:+.2f} MB) "
          f"| disk_free={free_gb:.1f} GB")
    return out_dir


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path, help="experiment YAML path")
    p.add_argument("overrides", nargs="*", help="key.sub=value overrides")
    p.add_argument("--splits", nargs="+", default=["valid", "test"], choices=("train", "valid", "test"),
                   help="splits to capture (default: valid test)")
    p.add_argument("--ckpt", default="auto", choices=("auto", "best", "last"),
                   help="checkpoint to load (default: auto -> best.pt else last.pt)")
    p.add_argument("--batch-size", type=int, default=None, help="eval batch size (default: min(eval.batch_size, 32))")
    p.add_argument("--max-examples", type=int, default=None, help="cap examples per block (smoke tests)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    dump_run_amplitudes(
        cfg,
        splits=tuple(args.splits),
        ckpt_choice=args.ckpt,
        batch_size=args.batch_size,
        max_examples=args.max_examples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
