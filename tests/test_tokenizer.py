"""Tests for the word-level tokenizer."""
from __future__ import annotations

import pytest

from qair.data.tokenizer import SPECIAL_TOKENS, WordTokenizer, split_words

TRAIN_TEXT = ["Every wumpus is a yumpus.", "Tom is a wumpus.", "Is Tom a yumpus or zumpus?"]


def test_split_words_separates_punctuation() -> None:
    assert split_words("Every wumpus is a yumpus.") == ["Every", "wumpus", "is", "a", "yumpus", "."]
    assert split_words("Is Tom a jompus or zhorpus?")[-2:] == ["zhorpus", "?"]


def test_special_tokens_have_fixed_ids() -> None:
    tok = WordTokenizer.build(TRAIN_TEXT)
    assert tok.itos[: len(SPECIAL_TOKENS)] == list(SPECIAL_TOKENS)
    assert (tok.pad_id, tok.unk_id, tok.bos_id, tok.eos_id) == (0, 1, 2, 3)
    assert (tok.sep_id, tok.cot_id, tok.end_cot_id, tok.ans_id) == (4, 5, 6, 7)


def test_vocab_is_deterministic_and_order_independent() -> None:
    assert WordTokenizer.build(TRAIN_TEXT).itos == WordTokenizer.build(reversed(TRAIN_TEXT)).itos


def test_unseen_words_map_to_unk() -> None:
    tok = WordTokenizer.build(TRAIN_TEXT)
    ids = tok.encode("Tom is a zogpus.")
    assert ids[3] == tok.unk_id and tok.unk_id not in ids[:3] + ids[4:]


@pytest.mark.parametrize("text", TRAIN_TEXT)
def test_encode_decode_roundtrip(text: str) -> None:
    tok = WordTokenizer.build(TRAIN_TEXT)
    assert tok.decode(tok.encode(text)) == text


def test_decode_can_skip_special_tokens() -> None:
    tok = WordTokenizer.build(TRAIN_TEXT)
    ids = [tok.bos_id, *tok.encode("Tom is a wumpus."), tok.eos_id]
    assert tok.decode(ids) == "<bos> Tom is a wumpus. <eos>"
    assert tok.decode(ids, skip_special=True) == "Tom is a wumpus."


def test_invalid_vocabularies_are_rejected() -> None:
    with pytest.raises(ValueError):
        WordTokenizer(["a", "b"])  # specials missing
    with pytest.raises(ValueError):
        WordTokenizer([*SPECIAL_TOKENS, "a", "a"])  # duplicate
