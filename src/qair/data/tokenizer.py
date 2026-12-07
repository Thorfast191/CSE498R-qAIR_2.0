"""Word-level tokenizer with a vocabulary built from the train split only (CLAUDE.md §5).

Text is split into words and single punctuation marks (`\\w+|[^\\w\\s]`), case preserved:
"Every wumpus is a yumpus." -> ["Every", "wumpus", "is", "a", "yumpus", "."].

The special tokens come first, at fixed ids, so `<pad>` is always 0:
    <pad>=0 <unk>=1 <bos>=2 <eos>=3 <sep>=4 <cot>=5 </cot>=6 <ans>=7
The remaining words are sorted alphabetically, so the same training text always gives the
same ids. Words never seen in train map to `<unk>`. `<sep>` is reserved and unused for now.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Sequence

SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>", "<sep>", "<cot>", "</cot>", "<ans>")
TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_NO_SPACE_BEFORE = {".", ",", "?", "!", ";", ":"}


def split_words(text: str) -> list[str]:
    """Split text into word and punctuation tokens."""
    return TOKEN_RE.findall(text)


class WordTokenizer:
    """Maps words to ids and back. Build it with `WordTokenizer.build(train_texts)`."""

    def __init__(self, itos: Sequence[str]) -> None:
        if tuple(itos[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError(f"vocabulary must start with the special tokens {SPECIAL_TOKENS}")
        if len(set(itos)) != len(itos):
            raise ValueError("vocabulary contains duplicate tokens")
        self.itos: list[str] = list(itos)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = (self.stoi[t] for t in SPECIAL_TOKENS[:4])
        self.sep_id, self.cot_id, self.end_cot_id, self.ans_id = (self.stoi[t] for t in SPECIAL_TOKENS[4:])

    @classmethod
    def build(cls, texts: Iterable[str]) -> WordTokenizer:
        """Build the vocabulary from `texts` (pass training text only)."""
        words = Counter(w for text in texts for w in split_words(text))
        return cls(list(SPECIAL_TOKENS) + sorted(w for w in words if w not in SPECIAL_TOKENS))

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        """Text -> token ids; unseen words become `<unk>`."""
        return [self.stoi.get(w, self.unk_id) for w in split_words(text)]

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        """Token ids -> readable text (no space before punctuation)."""
        out: list[str] = []
        for i in ids:
            tok = self.itos[int(i)]
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            if out and tok in _NO_SPACE_BEFORE:
                out[-1] += tok
            else:
                out.append(tok)
        return " ".join(out)
