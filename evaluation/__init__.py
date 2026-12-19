"""Evaluation utilities."""
from .perplexity import eval_batches_for_split, evaluate_split_perplexity
from .accuracy import evaluate_synthetic_accuracy
from .generalization import evaluate_generalization
from .gate_analysis import analyze_gate
from .gradient_analysis import analyze_gradients
from .evaluate import evaluate_checkpoint, generate_examples_for_checkpoint

__all__ = [
    "eval_batches_for_split",
    "evaluate_split_perplexity",
    "evaluate_synthetic_accuracy",
    "evaluate_generalization",
    "analyze_gate",
    "analyze_gradients",
    "evaluate_checkpoint",
    "generate_examples_for_checkpoint",
]
