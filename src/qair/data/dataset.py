"""PyTorch Dataset and collate function for the cached ProsQA records (CLAUDE.md §5).

The target format is chosen here, not in the cache, so every model shares one cache and
one vocabulary:

    no_cot: <bos> question <ans> answer <eos>
    cot:    <bos> question <cot> step_1 ... step_k </cot> <ans> answer <eos>

Items are already shifted for next-token prediction: `input_ids = seq[:-1]` and
`labels = seq[1:]`, with labels set to -100 wherever the target token is still part of
`<bos> question`. So the loss covers exactly the tokens after the question, and
`QuantumGPT.forward(input_ids, labels)` can use them directly.

`concept_index` is the position whose label is the answer's concept token (e.g. "zhorpus"
in "Tom is a zhorpus."). Evaluation reads the restricted two-candidate collapse there,
using `options` (the two candidate token ids in question order) and `label` (0 or 1, the
index of the gold option).

Usage (smoke check): python -m qair.data.dataset [CONFIG.yaml] [key=value ...]
prints one decoded, collated batch for each format.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Collection, Iterable, Sequence

import torch
from torch.utils.data import Dataset

from qair.config import FORMATS
from qair.data.tokenizer import WordTokenizer

IGNORE_INDEX = -100


@dataclass(frozen=True)
class Encoded:
    """One problem laid out as a full token sequence."""

    seq: list[int]      # the whole sequence, <bos> ... <eos>
    prompt_len: int     # len(<bos> question); generation starts after this
    concept_pos: int    # index in `seq` of the answer's concept token


def build_sequence(record: dict, fmt: str, tok: WordTokenizer) -> Encoded:
    """Lay out one cached record in the `no_cot` or `cot` format."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; expected one of {FORMATS}")
    prompt = [tok.bos_id, *record["question"]]
    if fmt == "no_cot":
        before_answer = [tok.ans_id]
    else:
        steps = [t for step in record["steps"] for t in step]
        before_answer = [tok.cot_id, *steps, tok.end_cot_id, tok.ans_id]
    seq = [*prompt, *before_answer, *record["answer"], tok.eos_id]
    concept_pos = len(prompt) + len(before_answer) + record["concept_pos"]
    return Encoded(seq=seq, prompt_len=len(prompt), concept_pos=concept_pos)


SUBSET_SEED = 0  # fixed on purpose: every run and every seed sees the same training subset


def stratified_subset(records: Sequence[dict], size: int | str, seed: int = SUBSET_SEED) -> list[dict]:
    """`size` records stratified by number of reasoning steps (or all of them for "full").

    Each step-count group gets a share proportional to its size (largest-remainder
    rounding, so the total is exactly `size`). Records are drawn within each group with
    a fixed-seed generator and returned in their original order.
    """
    if size == "full":
        return list(records)
    if not isinstance(size, int) or not 1 <= size <= len(records):
        raise ValueError(f"train_subset must be 'full' or 1..{len(records)}, got {size!r}")
    groups: dict[int, list[dict]] = {}
    for record in records:
        groups.setdefault(record["meta"]["n_steps"], []).append(record)
    keys = sorted(groups)
    exact = {k: size * len(groups[k]) / len(records) for k in keys}
    quota = {k: int(exact[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (exact[k] - quota[k], -k), reverse=True)[: size - sum(quota.values())]:
        quota[k] += 1
    chosen: list[dict] = []
    for k in keys:
        generator = torch.Generator().manual_seed(seed * 1000 + k)
        order = torch.randperm(len(groups[k]), generator=generator)[: quota[k]].tolist()
        chosen += [groups[k][i] for i in order]
    return sorted(chosen, key=lambda r: r["idx"])


def n_hops(record: dict) -> int:
    """Number of reasoning hops of a problem: the length of its gold chain (`len(steps)`)."""
    return record["meta"]["n_steps"]


def filter_hops(records: Sequence[dict], hops: Collection[int] | None) -> list[dict]:
    """The records whose hop count is in `hops` (all of them for None), in their order."""
    return list(records) if hops is None else [r for r in records if n_hops(r) in hops]


def split_by_hops(records: Sequence[dict], train_hops: Collection[int] | None,
                  eval_hops: Collection[int] | None) -> tuple[list[dict], list[dict]]:
    """Split an evaluation split into (in-distribution, held-out) records.

    The evaluated records are those with hops in `eval_hops` (None = all). Of these, the
    in-distribution block has hops the model was trained on (`train_hops`, None = all);
    the held-out block has the rest (empty when training used every hop).
    """
    evaluated = filter_hops(records, eval_hops)
    if train_hops is None:
        return evaluated, []
    return ([r for r in evaluated if n_hops(r) in train_hops],
            [r for r in evaluated if n_hops(r) not in train_hops])


def hops_label(records: Iterable[dict]) -> str:
    """Compact label of the hop counts present, e.g. "3-4", "5-6", "3-6", "4" or "3,5"."""
    values = sorted({n_hops(r) for r in records})
    runs: list[list[int]] = []
    for v in values:
        if runs and v == runs[-1][-1] + 1:
            runs[-1].append(v)
        else:
            runs.append([v])
    return ",".join(str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in runs) or "none"


class ProsQADataset(Dataset):
    """One split of the cached records, in one target format."""

    def __init__(self, records: Sequence[dict], tokenizer: WordTokenizer, fmt: str, max_len: int) -> None:
        """Lay out every record now, so an over-long sequence fails here and not mid-training.

        Raises:
            ValueError: if any `input_ids` would be longer than `max_len` (never truncated).
        """
        self.records = records
        self.tokenizer = tokenizer
        self.fmt = fmt
        self.encoded = [build_sequence(r, fmt, tokenizer) for r in records]
        too_long = [i for i, e in enumerate(self.encoded) if len(e.seq) - 1 > max_len]
        if too_long:
            longest = max(len(self.encoded[i].seq) - 1 for i in too_long)
            raise ValueError(f"{len(too_long)} sequences exceed max_len={max_len} "
                             f"(longest {longest}); increase model.max_len, never truncate")

    @classmethod
    def from_cache(cls, cache: dict, split: str, fmt: str, max_len: int) -> ProsQADataset:
        """Build a dataset from the dict returned by `qair.data.preprocess.load_or_build`."""
        return cls(cache["splits"][split], WordTokenizer(cache["vocab"]), fmt, max_len)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict[str, Any]:
        record, enc = self.records[i], self.encoded[i]
        seq = torch.tensor(enc.seq, dtype=torch.long)
        labels = seq[1:].clone()
        labels[: enc.prompt_len - 1] = IGNORE_INDEX  # targets still inside <bos> question
        return {
            "input_ids": seq[:-1],
            "labels": labels,
            "concept_index": enc.concept_pos - 1,  # labels[concept_index] == concept token
            "prompt_len": enc.prompt_len,
            "options": torch.tensor(record["options"], dtype=torch.long),
            "label": record["label"],
            "n_steps": record["meta"]["n_steps"],
            "n_nodes": record["meta"]["n_nodes"],
            "n_edges": record["meta"]["n_edges"],
            "idx": record["idx"],
        }


def collate(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a list of items into tensors: inputs with `pad_id`, labels with -100.

    Right padding is safe under the causal mask: real tokens never attend to the pads that
    come after them, and pad positions carry no loss.
    """
    lengths = torch.tensor([len(item["input_ids"]) for item in batch], dtype=torch.long)
    width = int(lengths.max())
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
    for row, item in enumerate(batch):
        n = len(item["input_ids"])
        input_ids[row, :n] = item["input_ids"]
        labels[row, :n] = item["labels"]
    out: dict[str, torch.Tensor] = {"input_ids": input_ids, "labels": labels, "lengths": lengths,
                                    "options": torch.stack([item["options"] for item in batch])}
    for key in ("concept_index", "prompt_len", "label", "n_steps", "n_nodes", "n_edges", "idx"):
        out[key] = torch.tensor([item[key] for item in batch], dtype=torch.long)
    return out


def make_collate(tokenizer: WordTokenizer):
    """A picklable collate function (works with DataLoader worker processes)."""
    return partial(collate, pad_id=tokenizer.pad_id)


def describe_batch(batch: dict[str, torch.Tensor], tok: WordTokenizer) -> str:
    """Human-readable dump of a collated batch (used by the smoke check)."""
    lines = [f"input_ids {tuple(batch['input_ids'].shape)}  labels {tuple(batch['labels'].shape)}  "
             f"lengths {batch['lengths'].tolist()}"]
    for row in range(batch["input_ids"].shape[0]):
        n = int(batch["lengths"][row])
        ids, labels = batch["input_ids"][row], batch["labels"][row]
        supervised = labels[labels != IGNORE_INDEX]
        c = int(batch["concept_index"][row])
        options = [tok.itos[int(o)] for o in batch["options"][row]]
        gold = options[int(batch["label"][row])]
        lines += [
            f"--- row {row} (idx {int(batch['idx'][row])}, {int(batch['n_steps'][row])} steps, "
            f"{int(batch['n_nodes'][row])} nodes, {int(batch['n_edges'][row])} edges)",
            f"input   : {tok.decode(ids[:n])}",
            f"loss on : {tok.decode(supervised)}   ({len(supervised)} of {n} positions)",
            f"collapse: labels[{c}] = {tok.itos[int(labels[c])]!r}; options (question order) = "
            f"{options}; gold = option {int(batch['label'][row])} = {gold!r}",
            f"padding : input_ids[{n}:] = {ids[n:].tolist()[:6]}{'...' if len(ids) - n > 6 else ''}, "
            f"labels[{n}:] = {labels[n:].tolist()[:6]}{'...' if len(ids) - n > 6 else ''}",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Print one decoded, collated train batch for each target format."""
    from torch.utils.data import DataLoader

    from qair.config import cli_config
    from qair.data.preprocess import DEFAULT_CONFIG, load_or_build  # local: preprocess imports us

    cfg = cli_config(argv, description=main.__doc__, default_file=DEFAULT_CONFIG)
    cache = load_or_build(cfg).cache
    tok = WordTokenizer(cache["vocab"])
    for fmt in FORMATS:
        ds = ProsQADataset.from_cache(cache, "train", fmt, cfg.model.max_len)
        batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, collate_fn=make_collate(tok))))
        print(f"\n===== format: {fmt} =====")
        print(describe_batch(batch, tok))


if __name__ == "__main__":
    main()
