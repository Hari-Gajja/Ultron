"""Out-of-distribution generalization analysis for synthetic tasks."""
from __future__ import annotations

from typing import Any, Dict, Optional

from data.dataloader import build_data_sources
from data.preprocess import get_tokenizer
from ultron.utils import resolve_device

from .accuracy import evaluate_synthetic_accuracy
from .perplexity import evaluate_split_perplexity


def evaluate_generalization(
    model,
    dataset: str,
    tokenizer=None,
    context_length: int = 64,
    batch_size: int = 32,
    max_batches: int = 20,
    accuracy_batch_size: int = 128,
    max_accuracy_samples: Optional[int] = None,
    device: str = "auto",
    seed: int = 42,
) -> Dict[str, Any]:
    tok = tokenizer or get_tokenizer(dataset)
    dev = resolve_device(device)
    sources = build_data_sources(dataset, tok, context_length, seed=seed)
    if sources["kind"] == "natural_language":
        return {
            "dataset": dataset,
            "status": "not_applicable",
            "reason": "natural-language datasets have contiguous in-distribution splits and no separate OOD split",
        }
    out: Dict[str, Any] = {"dataset": dataset, "status": "ok", "splits": {}}
    for split in ("validation", "test", "ood"):
        ev = evaluate_split_perplexity(
            model, dataset, split, tokenizer=tok, context_length=context_length,
            batch_size=batch_size, max_batches=max_batches, device=device, seed=seed,
        )
        acc = evaluate_synthetic_accuracy(
            model, sources[split], tokenizer=tok, max_samples=max_accuracy_samples,
            batch_size=accuracy_batch_size, device=device, return_examples=5,
        )
        out["splits"][split] = {"perplexity": ev, "accuracy": acc}
    test_loss = out["splits"]["test"]["perplexity"]["loss"]
    ood_loss = out["splits"]["ood"]["perplexity"]["loss"]
    test_acc = out["splits"]["test"]["accuracy"]["exact_match_accuracy"]
    ood_acc = out["splits"]["ood"]["accuracy"]["exact_match_accuracy"]
    out["id_vs_ood"] = {
        "test_loss": test_loss,
        "ood_loss": ood_loss,
        "loss_gap_ood_minus_test": ood_loss - test_loss,
        "loss_ratio_ood_over_test": (ood_loss / test_loss) if test_loss else None,
        "test_exact_match": test_acc,
        "ood_exact_match": ood_acc,
        "accuracy_drop_ood_minus_test": ood_acc - test_acc,
        "accuracy_ratio_ood_over_test": (ood_acc / test_acc) if test_acc else None,
    }
    return out
