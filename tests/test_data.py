from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from data.arithmetic import verify_arithmetic_sample
from data.dataloader import SyntheticSource, TokenStreamSource, build_data_sources
from data.logic import verify_logic_sample
from data.patterns import verify_pattern_sample
from data.preprocess import get_tokenizer
from data.sequences import verify_sequence_sample
from ultron.tokenizer import CharTokenizer


def test_token_stream_windows_are_contiguous_and_in_bounds():
    tokens = np.arange(100, 190, dtype=np.int64)
    src = TokenStreamSource(tokens, context_length=16)
    rng = np.random.default_rng(0)
    batch = src.sample_batch(8, rng)
    assert batch["input_ids"].shape == (8, 16)
    assert batch["targets"].shape == (8, 16)
    assert torch.equal(batch["targets"][:, :-1], batch["input_ids"][:, 1:])
    # inputs and targets both remain inside the stream
    assert int(batch["input_ids"].min()) >= tokens[0]
    assert int(batch["targets"].max()) <= tokens[-1]
    assert torch.equal(batch["loss_mask"], torch.ones_like(batch["input_ids"]))
    assert int(batch["targets"].max()) == int(batch["input_ids"][:, -1].max()) + 1
    with pytest.raises(ValueError):
        TokenStreamSource(np.arange(10), context_length=16)


def test_fixed_eval_batches_are_deterministic_unique_and_bounded():
    tokens = np.arange(0, 300, dtype=np.int64)
    src = TokenStreamSource(tokens, context_length=32)
    batches1 = src.fixed_eval_batches(batch_size=4, max_batches=5)
    batches2 = src.fixed_eval_batches(batch_size=4, max_batches=5)
    assert len(batches1) == len(batches2) == 5
    for b1, b2 in zip(batches1, batches2):
        assert torch.equal(b1["input_ids"], b2["input_ids"])
        assert torch.equal(b1["targets"], b2["targets"])
        assert int(b1["targets"].max()) <= tokens[-1]
        assert int(b1["input_ids"].min()) >= tokens[0]
    starts = [int(b["input_ids"][0, 0]) for b in batches1 if b["input_ids"].shape[0]]
    assert starts == sorted(starts)
    # Very small stream: window count is bounded by available valid starts.
    small = TokenStreamSource(np.arange(0, 40, dtype=np.int64), context_length=32)
    fixed = small.fixed_eval_batches(batch_size=64, max_batches=4)
    assert sum(b["input_ids"].shape[0] for b in fixed) == 8  # starts 0..7 inclusive
    starts_all = [int(x) for b in fixed for x in b["input_ids"][:, 0]]
    assert len(starts_all) == len(set(starts_all))
    assert max(starts_all) == 40 - 32 - 1


def test_synthetic_source_answer_only_loss_mask():
    tok = CharTokenizer(list("abc12 "))
    records = [
        {"input": "ab", "target": "c1", "task": "copy"},
        {"input": "a", "target": "2", "task": "arith"},
    ]
    src = SyntheticSource(records, tok, context_length=16, name="toy")
    assert len(src) == 2
    b = src.eval_batches(batch_size=2, max_batches=1)[0]
    # Row 0: prompt "ab" (2 chars) target "c1" (2 chars) + EOS => full len 5, x len 4
    row0 = src._encoded[0]
    assert len(row0["x"]) == 2 + 2 + 1 - 1
    assert row0["mask"] == [0, 1, 1, 1]  # first prompt token masked; target+EOS supervised
    assert row0["target_ids"][-1] == tok.eos_id
    # Row 1 (prompt len 1, target len 1): x is [prompt, target], both padded to context_length.
    assert b["attention_mask"][1].tolist() == [1, 1] + [0] * 14
    assert b["loss_mask"][1].tolist() == [1, 1] + [0] * 14
    assert b["targets"][1, 2].item() == 0
    assert int(b["loss_mask"].sum()) == len(row0["target_ids"]) + len(src._encoded[1]["target_ids"])
    # Deterministic batch sampling with same rng seed.
    s1 = src.sample_batch(4, np.random.default_rng(11))
    s2 = src.sample_batch(4, np.random.default_rng(11))
    assert torch.equal(s1["input_ids"], s2["input_ids"])
    # Context overflow raises clearly.
    with pytest.raises(ValueError):
        SyntheticSource(records, tok, context_length=3, name="too_small")


def test_prepared_splits_exist_and_validation_checks_pass():
    stats = json.loads(Path("reports/dataset_statistics.json").read_text(encoding="utf-8"))["datasets"]
    natural = ["shakespeare", "names", "tinystories"]
    synthetic = ["arithmetic", "sequences", "logic", "patterns"]
    for ds in natural + synthetic:
        checks = stats[ds]["checks"]
        assert checks.get("no_train_test_leakage") is True, ds
        if ds in natural:
            overlap = checks.get("cross_split_text_overlap", {})
            for pair, val in overlap.items():
                if isinstance(val, (int, float)):
                    assert val == 0, (ds, pair, val)
                elif isinstance(val, dict):
                    assert val.get("count", val.get("overlap", 0)) == 0, (ds, pair, val)
        else:
            assert checks.get("no_ood_leakage") is True, ds
            assert checks.get("label_verification_all_valid") is True, ds
            overlap = checks.get("cross_split_input_overlap", {})
            assert all(v == 0 for v in overlap.values()), (ds, overlap)
            group_overlap = checks.get("cross_split_commutative_group_overlap", {})
            assert all(v == 0 for v in group_overlap.values()), (ds, group_overlap)
    # Character-level counts for Shakespeare (units: characters).
    sh = stats["shakespeare"]["splits"]
    assert sh["train"]["characters"] > 900_000
    assert sh["validation"]["characters"] > 50_000
    assert sh["test"]["characters"] > 50_000
    assert stats["arithmetic"]["splits"]["ood"]["samples"] == 2000
    assert stats["sequences"]["splits"]["ood"]["samples"] == 2000
    assert stats["logic"]["splits"]["ood"]["samples"] == 1000
    assert stats["patterns"]["splits"]["ood"]["samples"] == 1000


def test_synthetic_records_pass_semantic_verifiers():
    verifiers = {
        "arithmetic": verify_arithmetic_sample,
        "sequences": verify_sequence_sample,
        "logic": verify_logic_sample,
        "patterns": verify_pattern_sample,
    }
    for ds, verifier in verifiers.items():
        p = Path("datasets/synthetic") / f"{ds}_test.jsonl"
        with p.open("r", encoding="utf-8") as fh:
            rows = [json.loads(next(fh)) for _ in range(25)]
        for r in rows:
            ok, msg = verifier(r)
            assert ok, f"{ds}: {msg} ({r})"
        # Every split has the requested record counts.
        stats = json.loads(Path("reports/dataset_statistics.json").read_text(encoding="utf-8"))["datasets"][ds]
        counts = stats["checks"]["split_counts"]
        assert all(v > 0 for v in counts.values())


def test_data_sources_cover_all_datasets_and_never_cross_splits():
    for ds in ("shakespeare", "names", "tinystories", "arithmetic", "sequences", "logic", "patterns"):
        tok = get_tokenizer(ds)
        src = build_data_sources(ds, tok, context_length=64)
        assert src["kind"] in ("natural_language", "synthetic")
        splits = ("train", "validation", "test") + (("ood",) if src["kind"] == "synthetic" else ())
        for split in splits:
            assert split in src
            if src["kind"] == "natural_language":
                batches = src[split].fixed_eval_batches(4, 1)
                assert len(batches) >= 1
                b = batches[0]
                assert b["input_ids"].shape[1] == 64
                assert int(b["input_ids"].max()) < tok.vocab_size
                assert int(b["targets"].max()) < tok.vocab_size
            else:
                assert len(src[split]) > 0
                prompts = src[split].prompts()
                assert all(p for p in prompts)
        # Synthetic splits are disjoint by input prompt and target pair.
        if src["kind"] == "synthetic":
            pairs = {}
            for split in splits:
                pairs[split] = set(zip(src[split].inputs(), src[split].targets()))
            names = list(pairs)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    assert not (pairs[names[i]] & pairs[names[j]]), (ds, names[i], names[j])
