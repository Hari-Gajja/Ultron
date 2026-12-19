"""High-level text generation from raw models or saved checkpoints."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import torch

from ultron.utils import resolve_device

from .sampling import generate_ids


def generate_text(
    model,
    tokenizer,
    prompt: str = "",
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.95,
    greedy: bool = False,
    seed: int = 42,
    device: str = "auto",
    context_length: int = 64,
    stop_on_eos: bool = True,
) -> Dict[str, Any]:
    dev = resolve_device(device)
    model.to(dev)
    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        # Empty prompt -> BOS.
        prompt_ids = [tokenizer.bos_id]
    prompt_ids = prompt_ids[-context_length:]
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    seq, reasons = generate_ids(
        model,
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
        eos_id=tokenizer.eos_id,
        context_length=context_length,
        generator=gen,
        stop_on_eos=stop_on_eos,
    )
    new_ids = seq[0, len(prompt_ids) :].detach().cpu().tolist()
    if new_ids and new_ids[-1] == tokenizer.eos_id:
        # keep EOS out of displayed continuation, record it in metadata
        pass
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return {
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "generated_ids": new_ids,
        "generated_text": text,
        "full_text": prompt + text,
        "stop_reason": reasons[0] if reasons else "unknown",
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "greedy": greedy,
        "seed": int(seed),
    }


def generate_from_checkpoint(
    checkpoint_path: str,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.95,
    greedy: bool = False,
    seed: int = 42,
    device: str = "auto",
) -> Dict[str, Any]:
    from benchmarks.models import model_from_checkpoint

    model, ckpt, tokenizer = model_from_checkpoint(checkpoint_path)
    if tokenizer is None:
        raise ValueError("Checkpoint does not include a tokenizer")
    ctx = getattr(model.config, "context_length", None) or getattr(model.config, "block_size", 64)
    out = generate_text(
        model,
        tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
        seed=seed,
        device=device,
        context_length=int(ctx),
    )
    out.update(
        {
            "checkpoint": str(checkpoint_path),
            "model_name": ckpt.get("model_name"),
            "checkpoint_step": ckpt.get("step"),
            "model_config": ckpt.get("model_config"),
            "trainable_parameters": ckpt.get("num_trainable_parameters"),
        }
    )
    return out
