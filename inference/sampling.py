"""Manual autoregressive decoding utilities (temperature, top-k, top-p, greedy)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch


def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, dict):
        out = out["logits"]
    return out


def _forward_logits(model, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    accepts = getattr(model, "forward_accepts_attention_mask", True)
    if accepts:
        out = model(input_ids, attention_mask=attention_mask)
    else:
        out = model(input_ids)
    return _extract_logits(out)


def filter_logits(logits: torch.Tensor, top_k: Optional[int] = None, top_p: Optional[float] = None) -> torch.Tensor:
    """Apply top-k and nucleus (top-p) filtering to a [B, V] logits tensor."""
    out = logits.clone()
    if top_k is not None and top_k > 0:
        k = min(int(top_k), out.size(-1))
        kth = torch.topk(out, k, dim=-1).values[..., -1:]
        out = out.masked_fill(out < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(out, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # Keep tokens whose cumulative probability is <= top_p plus the first token above it.
        remove = cumulative - sorted_probs > float(top_p)
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        out = torch.full_like(out, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return out


@torch.no_grad()
def generate_ids(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    greedy: bool = False,
    eos_id: Optional[int] = None,
    context_length: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    stop_on_eos: bool = True,
) -> Tuple[torch.Tensor, List[str]]:
    """Autoregressive generation for a batch of token ids ``[B, prompt_len]``.

    Returns the full sequences and a per-row stop reason.  The model is edited
    only through standard forward calls (no KV cache, no hidden APIs).
    """
    model.eval()
    if input_ids.ndim != 2:
        raise ValueError("input_ids must be [B, prompt_len]")
    device = input_ids.device
    if context_length is None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            context_length = getattr(cfg, "context_length", None) or getattr(cfg, "block_size", None)
    ctx = int(context_length or 64)
    seq = input_ids.clone()
    batch = seq.size(0)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    reasons = ["max_new_tokens"] * batch
    prompt_len = seq.size(1)
    for _ in range(int(max_new_tokens)):
        if bool(finished.all()):
            break
        window = seq[:, -ctx:]
        logits = _forward_logits(model, window)
        next_logits = logits[:, -1, :].float()
        if greedy or temperature is None or float(temperature) <= 0.0:
            next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            scaled = next_logits / float(temperature)
            scaled = filter_logits(scaled, top_k=top_k, top_p=top_p)
            probs = torch.softmax(scaled, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)
            # Rows with all -inf would have zero mass; fall back to uniform.
            zero_rows = probs.sum(dim=-1, keepdim=True) <= 0
            if bool(zero_rows.any()):
                probs = torch.where(zero_rows, torch.full_like(probs, 1.0 / probs.size(-1)), probs)
            next_tok = torch.multinomial(probs, num_samples=1, generator=generator)
        seq = torch.cat([seq, next_tok], dim=1)
        if eos_id is not None:
            newly = (next_tok.squeeze(-1) == int(eos_id)) & (~finished)
            if stop_on_eos and bool(newly.any()):
                finished = finished | newly
                for i in range(batch):
                    if bool(newly[i]) and reasons[i] == "max_new_tokens":
                        reasons[i] = "eos"
    return seq, reasons


@torch.no_grad()
def batched_greedy_by_length(
    model,
    prompts: List[List[int]],
    max_new_tokens: int,
    eos_id: int,
    context_length: int = 64,
    batch_size: int = 128,
    device: Optional[torch.device] = None,
) -> List[List[int]]:
    """Greedy-decode prompts grouped by identical prompt length.

    Grouping avoids positional/padding artifacts for models that (like official
    nanoGPT or recurrent baselines) do not consume an attention mask.  Returns
    only newly generated tokens per prompt, stopping at EOS (inclusive).
    """
    if not prompts:
        return []
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    results: List[List[int]] = [[] for _ in prompts]
    groups: Dict[int, List[int]] = {}
    for i, p in enumerate(prompts):
        groups.setdefault(len(p), []).append(i)
    for length, indices in sorted(groups.items()):
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            batch_prompts = [prompts[i] for i in chunk]
            seq = torch.tensor(batch_prompts, dtype=torch.long, device=device)
            b = seq.size(0)
            generated: List[List[int]] = [[] for _ in range(b)]
            done = [False] * b
            for _ in range(int(max_new_tokens)):
                if all(done):
                    break
                window = seq[:, -context_length:]
                logits = _forward_logits(model, window)
                nxt = logits[:, -1, :].argmax(dim=-1)
                seq = torch.cat([seq, nxt.view(-1, 1)], dim=1)
                nxt_list = nxt.detach().cpu().tolist()
                for j, tok in enumerate(nxt_list):
                    if not done[j]:
                        generated[j].append(int(tok))
                        if int(tok) == int(eos_id):
                            done[j] = True
            for j, i in enumerate(chunk):
                results[i] = generated[j]
    return results
