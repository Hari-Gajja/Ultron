"""Secondary recurrent language-model baselines (LSTM, GRU, RNN)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import torch
from torch import nn


@dataclass
class RecurrentConfig:
    cell: str = "lstm"
    vocab_size: int = 64
    embedding_dim: int = 12
    hidden_dim: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    output_bias: bool = True
    context_length: int = 64
    target_parameters: int = 10000

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RecurrentLanguageModel(nn.Module):
    """Standard causal recurrent LM: embedding -> RNN family -> linear head."""

    forward_accepts_attention_mask = False

    def __init__(self, config: RecurrentConfig) -> None:
        super().__init__()
        if config.cell not in {"lstm", "gru", "rnn"}:
            raise ValueError(f"Unsupported recurrent cell: {config.cell}")
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.embedding_dim)
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[config.cell]
        self.rnn = rnn_cls(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            nonlinearity="tanh" if config.cell == "rnn" else None,
        ) if config.cell == "rnn" else rnn_cls(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(config.hidden_dim, config.vocab_size, bias=config.output_bias)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        for name, p in self.rnn.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        out, _ = self.rnn(x)
        return self.head(out)
