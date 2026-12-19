from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ultron.tokenizer import CharTokenizer


def test_special_tokens_and_roundtrip():
    tok = CharTokenizer(list("cab"))
    assert tok.pad_id == 0 and tok.bos_id == 1 and tok.eos_id == 2 and tok.unk_id == 3
    assert tok.vocab_size == 7
    assert tok.chars == ["c", "a", "b"]  # constructor preserves supplied order
    ids = tok.encode("cab", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
    assert tok.decode(ids, skip_special_tokens=True) == "cab"
    assert tok.decode(ids) == "<BOS>cab<EOS>"
    # Unknown characters map to UNK unless forbidden.
    assert tok.encode("z") == [tok.unk_id]
    with pytest.raises(KeyError):
        tok.encode("z", allow_unknown=False)
    with pytest.raises(ValueError):
        CharTokenizer(["ab"])
    with pytest.raises(ValueError):
        CharTokenizer(["x"], special_tokens=["<BOS>"])


def test_build_from_texts_is_deterministic_and_sorted_by_codepoint():
    texts = ["banana", "cabbage", "aaa"]
    tok = CharTokenizer.build_from_texts(texts, max_vocab_size=64)
    assert tok.chars == sorted(set("".join(texts)), key=ord)
    assert tok.metadata["native_unique_chars"] == len(set("".join(texts)))
    assert tok.metadata["expanded_beyond_budget"] is False
    tok2 = CharTokenizer.build_from_texts(texts, max_vocab_size=64)
    assert tok.to_dict() == tok2.to_dict()


def test_vocab_budget_expansion_and_truncation_modes():
    text = "aaaaabbbbbcccccdddddeeeee"  # 5 distinct chars
    expanded = CharTokenizer.build_from_texts([text], max_vocab_size=8, expand_if_needed=True)
    assert expanded.vocab_size == 4 + 5
    assert expanded.metadata["expanded_beyond_budget"] is True
    assert expanded.metadata["coverage_of_training_characters"] == 1.0
    assert expanded.metadata["training_unknown_rate"] == 0.0

    truncated = CharTokenizer.build_from_texts([text], max_vocab_size=8, expand_if_needed=False)
    assert truncated.vocab_size == 8
    assert truncated.metadata["expanded_beyond_budget"] is False
    assert truncated.metadata["retained_chars"] == 4
    assert 0.0 < truncated.metadata["coverage_of_training_characters"] < 1.0
    assert truncated.metadata["training_unknown_rate"] > 0.0
    # The truncated character actually encodes to UNK.
    assert len(truncated.encode(text)) == len(text)
    assert truncated.unk_id in truncated.encode(text)


def test_encode_batch_padding_truncation_and_attention_mask():
    tok = CharTokenizer(list("abcdef"))
    batch = tok.encode_batch(["ab", "abcd", "a"], padding=True)
    assert len(batch["input_ids"]) == 3
    assert batch["lengths"] == [2, 4, 1]
    assert all(len(row) == 4 for row in batch["input_ids"])
    assert batch["attention_mask"][0] == [1, 1, 0, 0]
    assert batch["attention_mask"][1] == [1, 1, 1, 1]
    assert batch["attention_mask"][2] == [1, 0, 0, 0]
    assert all(v == tok.pad_id for v in batch["input_ids"][0][2:])
    trimmed = tok.encode_batch(["abcdef"], max_length=3, padding=False)
    assert trimmed["lengths"] == [3]
    with pytest.raises(ValueError):
        tok.encode_batch(["a", "abc"], padding=False)
    mult = tok.encode_batch(["a", "ab"], pad_to_multiple_of=8)
    assert len(mult["input_ids"][0]) == 8


def test_normalize_modes():
    tok = CharTokenizer(list("abc"))
    assert tok.normalize("  Abc  ", "lower_strip") == "abc"
    assert tok.normalize("a\r\nb", "line_endings") == "a\nb"
    assert tok.normalize(" a ", "none") == " a "
    with pytest.raises(ValueError):
        tok.normalize("x", "bogus")


def test_save_load_roundtrip(tmp_path):
    tok = CharTokenizer.build_from_texts(["hello world"], max_vocab_size=64, metadata={"source": "unit-test"})
    p = tmp_path / "tokenizer.json"
    tok.save(p)
    loaded = CharTokenizer.load(p)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.id_to_token == tok.id_to_token
    assert loaded.metadata["source"] == "unit-test"
    assert loaded.encode("hello") == tok.encode("hello")
    # from_dict reconstructs identical tokenizer
    assert CharTokenizer.from_dict(tok.to_dict()).to_dict() == tok.to_dict()


def test_prepared_dataset_tokenizers_are_consistent():
    manifest = json.loads(Path("datasets/manifests/tokenizer_manifest.json").read_text(encoding="utf-8"))
    expected = {"shakespeare": 69, "names": 30, "tinystories": 94, "arithmetic": 19, "sequences": 42, "logic": 17, "patterns": 42}
    for ds, vocab in expected.items():
        info = manifest[ds]
        assert info["vocab_size"] == vocab, ds
        tok = CharTokenizer.load(Path(info["path"]))
        assert tok.vocab_size == vocab
        assert tok.chars == sorted(tok.chars, key=ord)
        # Loopback holds for every character in the trained vocabulary.
        for ch in tok.chars:
            assert tok.decode(tok.encode(ch)) == ch
        for split, rate_info in (info.get("unknown_rates") or {}).items():
            rate = rate_info.get("unknown_rate", rate_info) if isinstance(rate_info, dict) else rate_info
            # Prepared splits cover the training characters almost exactly; on
            # the bounded TinyStories validation subsample 3/791,515 characters
            # are unseen (< 4e-6).  Allow that tiny bounded tail honestly.
            assert 0.0 <= float(rate) <= 1e-4, (ds, split, rate_info)
