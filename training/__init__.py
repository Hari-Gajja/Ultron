"""ULTRON training primitives: optimizer, scheduler, masked loss, checkpoints, logging, trainer."""
from .optimizer import build_optimizer, optimizer_summary
from .scheduler import WarmupCosineScheduler
from .loss import masked_cross_entropy, perplexity_from_loss
from .checkpoint import save_checkpoint, load_checkpoint, find_latest_checkpoint
from .logger import TrainingLogger
from .trainer import Trainer, TrainingConfig, load_training_config, evaluate_loss

__all__ = [
    "build_optimizer",
    "optimizer_summary",
    "WarmupCosineScheduler",
    "masked_cross_entropy",
    "perplexity_from_loss",
    "save_checkpoint",
    "load_checkpoint",
    "find_latest_checkpoint",
    "TrainingLogger",
    "Trainer",
    "TrainingConfig",
    "load_training_config",
    "evaluate_loss",
]
