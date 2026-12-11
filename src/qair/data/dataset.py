"""PyTorch Dataset and collate function for the cached ProsQA records (CLAUDE.md §5).

The input encoding (`data.format`) and the target format (`data.fmt`) are both chosen here,
not in the cache, so every model shares one cache:

    text, no_cot:      <bos> question <ans> answer <eos>
    text, cot:         <bos> question <cot> step_1 ... step_k </cot> <ans> answer <eos>
    symbolic, no_cot:  <bos> u v | ... | u v [Q] c1 c2 [R] root <ans> t <eos>
    symbolic, cot:     <bos> u v | ... [R] root <cot> n1 ... nD </cot> <ans> t <eos>

(The symbolic encoding follows Zhu et al. 2025; see `qair.data.symbolic`.) The text format
uses the vocabulary built from the train split; the symbolic one a fixed vocabulary.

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

from qair.config import DATA_FORMATS, FORMATS
from qair.data.symbolic import encode_symbolic, layout_rng, shortest_path_layers, symbolic_tokenizer
from qair.data.tokenizer import WordTokenizer

IGNORE_INDEX = -100


@dataclass(frozen=True)
class Encoded:
    """One problem laid out as a full token sequence, with what evaluation needs.

    Everything that depends on the layout lives here (not in the cached record), because
    the symbolic layout may change the candidate order and the token ids every epoch."""

    seq: list[int]          # the whole sequence, <bos> ... <eos>
    prompt_len: int         # len(<bos> question); generation starts after this
    concept_pos: int        # index in `seq` of the answer's concept token
    options: list[int]      # the two candidates' token ids, in the order the prompt shows them
    label: int              # which option is the gold answer (0 or 1)
    answer: list[int]       # tokens between <ans> and <eos>
    answer_concept: int     # index of the concept token inside `answer`


def build_sequence(record: dict, fmt: str, tok: WordTokenizer) -> Encoded:
    """Lay out one cached record in the text encoding, `no_cot` or `cot` format."""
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
    return Encoded(seq=seq, prompt_len=len(prompt), concept_pos=concept_pos, options=list(record["options"]),
                   label=record["label"], answer=list(record["answer"]), answer_concept=record["concept_pos"])


def tokenizer_for(cache: dict, data_format: str) -> WordTokenizer:
    """The tokenizer of an input encoding: the train-split vocabulary for text, the fixed
    symbolic vocabulary for symbolic."""
    if data_format not in DATA_FORMATS:
        raise ValueError(f"unknown data format {data_format!r}; expected one of {DATA_FORMATS}")
    return WordTokenizer(cache["vocab"]) if data_format == "text" else symbolic_tokenizer()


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
    """One split of the cached records, in one input encoding and one target format.

    Args:
        records: cached ProsQA records.
        tokenizer: `tokenizer_for(cache, data_format)`.
        fmt: target format, "no_cot" or "cot".
        max_len: longest allowed model input (sequences are never truncated).
        data_format: input encoding, "text" or "symbolic".
        relabel: symbolic only: random node ids instead of the ProsQA index.
        reshuffle: symbolic only: `set_epoch` re-draws every layout (edge order, candidate
            order, chain-of-thought path, and node ids if relabelling) for each epoch.
            Without it, every example keeps one fixed layout (as for evaluation).
    """

    def __init__(self, records: Sequence[dict], tokenizer: WordTokenizer, fmt: str, max_len: int,
                 data_format: str = "text", relabel: bool = False, reshuffle: bool = False) -> None:
        """Lay out every record now, so an over-long sequence fails here and not mid-training.

        Raises:
            ValueError: if any `input_ids` would be longer than `max_len` (never truncated).
        """
        if data_format not in DATA_FORMATS:
            raise ValueError(f"unknown data format {data_format!r}; expected one of {DATA_FORMATS}")
        if data_format == "text" and (relabel or reshuffle):
            raise ValueError("relabel and reshuffle need the symbolic data format")
        self.records = records
        self.tokenizer = tokenizer
        self.fmt, self.data_format = fmt, data_format
        self.relabel, self.reshuffle = relabel, reshuffle
        self.layers = ([shortest_path_layers(r["graph"]["edges"], r["graph"]["root"], r["graph"]["target"])
                        for r in records] if data_format == "symbolic" else None)
        self.encoded = self._encode()
        # Every layout of an example has the same length, so checking one layout suffices.
        too_long = [i for i, e in enumerate(self.encoded) if len(e.seq) - 1 > max_len]
        if too_long:
            longest = max(len(self.encoded[i].seq) - 1 for i in too_long)
            raise ValueError(f"{len(too_long)} sequences exceed max_len={max_len} "
                             f"(longest {longest}); increase model.max_len, never truncate")

    def _encode(self, seed: int | None = None, epoch: int | None = None) -> list[Encoded]:
        """Lay out every record: the fixed layout, or the (seed, epoch) training layout."""
        if self.data_format == "text":
            return [build_sequence(r, self.fmt, self.tokenizer) for r in self.records]
        out = []
        for r, layers in zip(self.records, self.layers):
            ex = encode_symbolic(r, self.fmt, self.tokenizer, layers, layout_rng(r["idx"], seed, epoch),
                                 shuffle_candidates=epoch is not None, relabel=self.relabel)
            out.append(Encoded(seq=ex.seq, prompt_len=ex.prompt_len, concept_pos=ex.concept_pos,
                               options=ex.options, label=ex.label, answer=ex.answer, answer_concept=0))
        return out

    def set_epoch(self, seed: int, epoch: int) -> None:
        """Use the layouts of training epoch `epoch` (a pure function of seed and epoch, so a
        resumed run sees exactly the same data). A no-op unless `reshuffle` is set."""
        if self.reshuffle:
            self.encoded = self._encode(seed, epoch)

    @classmethod
    def from_cache(cls, cache: dict, split: str, fmt: str, max_len: int, data_format: str = "text",
                   relabel: bool = False, reshuffle: bool = False) -> ProsQADataset:
        """Build a dataset from the dict returned by `qair.data.preprocess.load_or_build`."""
        return cls(cache["splits"][split], tokenizer_for(cache, data_format), fmt, max_len,
                   data_format, relabel, reshuffle)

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
            "options": torch.tensor(enc.options, dtype=torch.long),
            "label": enc.label,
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
    """Print one decoded, collated train batch for each input encoding and target format."""
    from torch.utils.data import DataLoader

    from qair.config import cli_config
    from qair.data.preprocess import DEFAULT_CONFIG, load_or_build  # local: preprocess imports us

    cfg = cli_config(argv, description=main.__doc__, default_file=DEFAULT_CONFIG)
    cache = load_or_build(cfg).cache
    for data_format in DATA_FORMATS:
        tok = tokenizer_for(cache, data_format)
        for fmt in FORMATS:
            ds = ProsQADataset.from_cache(cache, "train", fmt, cfg.model.max_len, data_format)
            batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, collate_fn=make_collate(tok))))
            print(f"\n===== {data_format}, {fmt} =====")
            print(describe_batch(batch, tok))


if __name__ == "__main__":
    main()
