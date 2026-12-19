"""ULTRON-CDFN Nano v0.1 package.

A from-scratch experimental decoder-only language model with a manually
implemented causal self-attention block and a Cognitive Dual-Path Feedback
Network feed-forward subsystem.
"""
from .tokenizer import CharTokenizer
from .model import ULTRONCDFN, UltronConfig, build_ultron_model

__all__ = ["CharTokenizer", "ULTRONCDFN", "UltronConfig", "build_ultron_model"]
__version__ = "0.1.0"
