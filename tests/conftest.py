"""Shared pytest fixtures for ULTRON-CDFN tests."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from ultron import ULTRONCDFN, UltronConfig
from ultron.tokenizer import CharTokenizer


def make_tiny_config(**overrides) -> UltronConfig:
    cfg = dict(
        vocab_size=16,
        context_length=16,
        embedding_dimension=8,
        attention_heads=2,
        head_dimension=4,
        transformer_blocks=1,
        primary_ffn_hidden=12,
        secondary_ffn_hidden=8,
        refinement_hidden=6,
        correction_hidden=4,
        dropout=0.0,
        linear_bias=True,
        output_projection_bias=False,
        weight_tying=True,
        target_parameters=1000,
        parameter_tolerance=0.5,
    )
    cfg.update(overrides)
    return UltronConfig(**cfg)


def make_tiny_tokenizer() -> CharTokenizer:
    return CharTokenizer(list("abcdef0123456789 "))


@pytest.fixture
def tiny_config():
    return make_tiny_config()


@pytest.fixture
def tiny_model(tiny_config):
    torch.manual_seed(0)
    m = ULTRONCDFN(tiny_config)
    m.eval()
    return m


@pytest.fixture
def tiny_tokenizer():
    return make_tiny_tokenizer()


@pytest.fixture
def tiny_batch():
    torch.manual_seed(123)
    b, t, v = 2, 12, 16
    x = torch.randint(0, v, (b, t))
    y = torch.randint(0, v, (b, t))
    mask = torch.ones_like(x)
    mask[1, -3:] = 0
    attn = torch.ones_like(x)
    attn[1, -3:] = 0
    return {"input_ids": x, "targets": y, "loss_mask": mask, "attention_mask": attn}
