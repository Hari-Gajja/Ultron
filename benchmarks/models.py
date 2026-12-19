"""Model factory and checkpoint reconstruction shared by inference and evaluation."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import nn

from ultron.model import ULTRONCDFN, UltronConfig
from ultron.tokenizer import CharTokenizer

from .parameter_match import (
    NanoGPTAdapter,
    NanoGPTConfig,
    RecurrentConfig,
    RecurrentLanguageModel,
    build_ultron_model,
    nanogpt_search,
    recurrent_search,
)


def build_model_for_dataset(
    model_name: str,
    vocab_size: int,
    context_length: int = 64,
    ablation_overrides: Optional[Dict[str, Any]] = None,
    parameter_matched: bool = True,
    target_parameters: int = 10000,
    tolerance: float = 0.005,
    nanogpt_tolerance: float = 0.01,
    fixed_hidden: Optional[Sequence[str]] = None,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """Instantiate ULTRON or a parameter-matched baseline for the given vocabulary."""
    name = model_name.lower()
    if name in ("ultron", "ultron-cdfn", "ultron_cdfn"):
        model, rec = build_ultron_model(
            vocab_size,
            context_length,
            ablation_overrides,
            parameter_matched=parameter_matched,
            target_parameters=target_parameters,
            tolerance=tolerance,
            fixed_hidden=fixed_hidden,
        )
        return model, model.config, rec
    if name in ("nanogpt", "nano-gpt"):
        search = nanogpt_search(vocab_size, context_length, target_parameters, nanogpt_tolerance)
        cfg = NanoGPTConfig(
            vocab_size=search["vocab_size"],
            block_size=search["block_size"],
            n_layer=search["n_layer"],
            n_head=search["n_head"],
            n_embd=search["n_embd"],
            dropout=search["dropout"],
            bias=search["bias"],
            target_parameters=target_parameters,
        )
        model = NanoGPTAdapter(cfg)
        rec = {"model_type": "nanogpt", **search, "verified_actual_parameters": model.num_trainable_parameters()}
        return model, cfg, rec
    if name in ("lstm", "gru", "rnn"):
        search = recurrent_search(vocab_size, name, context_length, target_parameters, nanogpt_tolerance)
        cfg = RecurrentConfig(
            cell=search["cell"],
            vocab_size=search["vocab_size"],
            embedding_dim=search["embedding_dim"],
            hidden_dim=search["hidden_dim"],
            num_layers=search["num_layers"],
            dropout=search["dropout"],
            output_bias=search["output_bias"],
            context_length=context_length,
            target_parameters=target_parameters,
        )
        model = RecurrentLanguageModel(cfg)
        rec = {"model_type": "recurrent", **search, "verified_actual_parameters": model.num_trainable_parameters()}
        return model, cfg, rec
    raise KeyError(f"Unknown model name: {model_name}")


def model_from_checkpoint(path: str) -> Tuple[nn.Module, Dict[str, Any], Optional[CharTokenizer]]:
    """Reconstruct a trained model + tokenizer from a saved project checkpoint."""
    from training.checkpoint import load_checkpoint

    ckpt = load_checkpoint(path, map_location="cpu")
    model_name = str(ckpt.get("model_name", "ultron")).lower()
    cfg = ckpt.get("model_config") or {}
    if model_name in ("ultron", "ultron-cdfn", "ultron_cdfn"):
        model = ULTRONCDFN(UltronConfig.from_dict(cfg))
    elif model_name in ("nanogpt", "nano-gpt"):
        valid = {k: cfg[k] for k in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd", "dropout", "bias") if k in cfg}
        model = NanoGPTAdapter(NanoGPTConfig(**valid))
    elif model_name in ("lstm", "gru", "rnn"):
        valid = {k: cfg[k] for k in ("cell", "vocab_size", "embedding_dim", "hidden_dim", "num_layers", "dropout", "output_bias", "context_length") if k in cfg}
        valid.setdefault("cell", model_name)
        model = RecurrentLanguageModel(RecurrentConfig(**valid))
    else:
        raise ValueError(f"Unsupported model_name in checkpoint: {model_name}")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tok_data = ckpt.get("tokenizer")
    tokenizer = CharTokenizer.from_dict(tok_data) if tok_data else None
    return model, ckpt, tokenizer
