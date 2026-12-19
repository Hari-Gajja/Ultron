"""Complete ULTRON-CDFN Nano v0.1 language model."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .embeddings import TokenEmbeddings
from .initialization import initialize_weights
from .positional_encoding import SinusoidalPositionalEncoding
from .transformer_block import UltronBlock


@dataclass
class UltronConfig:
    """Configuration for a decoder-only ULTRON-CDFN model."""

    vocab_size: int = 64
    context_length: int = 64
    embedding_dimension: int = 24
    attention_heads: int = 2
    head_dimension: int = 12
    transformer_blocks: int = 1
    primary_ffn_hidden: int = 58
    secondary_ffn_hidden: int = 24
    refinement_hidden: int = 12
    correction_hidden: int = 8
    dropout: float = 0.0
    activation: str = "gelu"
    normalization: str = "layernorm"
    positional_encoding: str = "sinusoidal"
    weight_tying: bool = True
    linear_bias: bool = True
    output_projection_bias: bool = False
    # CDFN ablation switches
    use_primary: bool = True
    use_secondary: bool = True
    use_refinement: bool = True
    use_correction: bool = True
    gate_mode: str = "adaptive"
    gate_fixed: float = 0.5
    # Initialization (all weights drawn from scratch, deterministic under seed)
    embedding_init_std: float = 0.2
    linear_init: str = "xavier_normal"
    residual_projection_scale: float = 0.7071067811865476
    pad_token_id: int = 0
    # Optional metadata (ignored as model hyperparameters)
    target_parameters: int = 10000
    parameter_tolerance: float = 0.005

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UltronConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        # Accept visual/config aliases used in YAML.
        if "context_length" not in filtered and "block_size" in data:
            filtered["context_length"] = data["block_size"]
        if "embedding_dimension" not in filtered and "n_embd" in data:
            filtered["embedding_dimension"] = data["n_embd"]
        return cls(**filtered)


class ULTRONCDFN(nn.Module):
    """Decoder-only causal language model with the CDFN feed-forward subsystem."""

    def __init__(self, config: UltronConfig) -> None:
        super().__init__()
        self.config = config
        if config.embedding_dimension != config.attention_heads * config.head_dimension:
            raise ValueError(
                "embedding_dimension must equal attention_heads * head_dimension: "
                f"{config.embedding_dimension} != {config.attention_heads} * {config.head_dimension}"
            )
        if config.normalization.lower() != "layernorm":
            raise ValueError("Only LayerNorm is implemented for ULTRON v0.1")
        if config.positional_encoding.lower() != "sinusoidal":
            raise ValueError("Only sinusoidal positional encoding is implemented for ULTRON v0.1")
        if config.context_length <= 0 or config.transformer_blocks <= 0:
            raise ValueError("context_length and transformer_blocks must be positive")

        self.embed = TokenEmbeddings(
            vocab_size=config.vocab_size,
            d_model=config.embedding_dimension,
            padding_idx=None,
        )
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=config.embedding_dimension,
            max_length=config.context_length,
            dropout=config.dropout,
        )
        self.blocks = nn.ModuleList(
            [
                UltronBlock(
                    d_model=config.embedding_dimension,
                    n_heads=config.attention_heads,
                    dropout=config.dropout,
                    bias=config.linear_bias,
                    activation=config.activation,
                    primary_ffn_hidden=config.primary_ffn_hidden,
                    secondary_ffn_hidden=config.secondary_ffn_hidden,
                    refinement_hidden=config.refinement_hidden,
                    correction_hidden=config.correction_hidden,
                    use_primary=config.use_primary,
                    use_secondary=config.use_secondary,
                    use_refinement=config.use_refinement,
                    use_correction=config.use_correction,
                    gate_mode=config.gate_mode,
                    gate_fixed=config.gate_fixed,
                )
                for _ in range(config.transformer_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(config.embedding_dimension)
        self.output_projection: Optional[nn.Linear] = None
        if not config.weight_tying:
            self.output_projection = nn.Linear(
                config.embedding_dimension,
                config.vocab_size,
                bias=config.output_projection_bias,
            )
        initialize_weights(
            self,
            embedding_std=config.embedding_init_std,
            linear_init=config.linear_init,
            residual_scale=config.residual_projection_scale,
        )

    # ------------------------------------------------------------------
    # Properties and parameter accounting
    # ------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    @property
    def context_length(self) -> int:
        return self.config.context_length

    @property
    def d_model(self) -> int:
        return self.config.embedding_dimension

    def tied_embedding_weight(self) -> torch.Tensor:
        return self.embed.weight

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_parameters(self) -> int:
        return self.num_trainable_parameters()

    def parameter_breakdown(self) -> List[Dict[str, Any]]:
        """Group every trainable parameter into its architectural component."""
        group_order = [
            "Token embeddings (tied output projection)",
            "Attention projections (Q, K, V, O)",
            "LayerNorm modules",
            "Primary FFN",
            "Independent feature network (Q)",
            "Refinement network (R)",
            "Correction network (C)",
            "Adaptive gate (G)",
            "Untied output projection",
            "Other",
        ]
        group_sums: Dict[str, int] = {g: 0 for g in group_order}
        total = self.num_trainable_parameters()
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            n = param.numel()
            if name.startswith("embed."):
                g = "Token embeddings (tied output projection)"
            elif ".attention." in name or name.startswith("attention."):
                g = "Attention projections (Q, K, V, O)"
            elif "norm" in name.lower():
                g = "LayerNorm modules"
            elif ".cdfn.primary." in name or name.startswith("primary."):
                g = "Primary FFN"
            elif ".cdfn.secondary." in name or name.startswith("secondary."):
                g = "Independent feature network (Q)"
            elif ".cdfn.refinement." in name or name.startswith("refinement."):
                g = "Refinement network (R)"
            elif ".cdfn.correction." in name or name.startswith("correction."):
                g = "Correction network (C)"
            elif ".cdfn.gate." in name or name.startswith("gate."):
                g = "Adaptive gate (G)"
            elif name.startswith("output_projection."):
                g = "Untied output projection"
            else:
                g = "Other"
            group_sums[g] += n
        # Count distinct module prefixes for each non-empty group (e.g. 3 LayerNorms).
        group_modules: Dict[str, int] = {g: 0 for g in group_order}
        for mod_name, _ in self.named_modules():
            if not mod_name:
                continue
            if mod_name.endswith("norm"):
                group_modules["LayerNorm modules"] += 1
            elif ".attention" in mod_name and mod_name.endswith("attention"):
                group_modules["Attention projections (Q, K, V, O)"] += 1
            elif ".cdfn.primary" in mod_name and mod_name.endswith("primary"):
                group_modules["Primary FFN"] += 1
            elif ".cdfn.secondary" in mod_name and mod_name.endswith("secondary"):
                group_modules["Independent feature network (Q)"] += 1
            elif ".cdfn.refinement" in mod_name and mod_name.endswith("refinement"):
                group_modules["Refinement network (R)"] += 1
            elif ".cdfn.correction" in mod_name and mod_name.endswith("correction"):
                group_modules["Correction network (C)"] += 1
            elif ".cdfn.gate" in mod_name and mod_name.endswith("gate"):
                group_modules["Adaptive gate (G)"] += 1
        rows: List[Dict[str, Any]] = []
        accounted = 0
        for g in group_order:
            if group_sums[g] == 0:
                continue
            accounted += group_sums[g]
            row = {
                "component": g,
                "parameters": int(group_sums[g]),
                "percentage": round(100.0 * group_sums[g] / total, 3) if total else 0.0,
            }
            if group_modules[g]:
                row["modules"] = int(group_modules[g])
            rows.append(row)
        if accounted != total:
            raise RuntimeError(f"Parameter breakdown accounted for {accounted} of {total}")
        return rows

    def shape_summary(self) -> List[Dict[str, Any]]:
        """Name, shape, and size of every trainable parameter."""
        return [
            {"name": name, "shape": list(param.shape), "parameters": int(param.numel())}
            for name, param in self.named_parameters()
            if param.requires_grad
        ]

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = False,
        return_attn_weights: bool = False,
        collect_diagnostics: bool = False,
    ):
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape [B, T], got {tuple(input_ids.shape)}")
        b, t = input_ids.shape
        if t > self.config.context_length:
            raise ValueError(
                f"Sequence length {t} exceeds context_length {self.config.context_length}"
            )
        x = self.embed(input_ids)  # [B, T, D]
        x = self.pos_encoding(x)
        last_attn: Optional[torch.Tensor] = None
        last_info: Dict[str, Any] = {}
        all_block_diagnostics: List[Dict[str, Any]] = []
        for block in self.blocks:
            x, info = block(
                x,
                attention_mask=attention_mask,
                return_attn_weights=return_attn_weights,
                collect_diagnostics=collect_diagnostics,
            )
            last_info = info
            last_attn = info.get("attention_weights")
            if collect_diagnostics:
                all_block_diagnostics.append(info.get("diagnostics", {}))
        x = self.final_norm(x)
        if self.output_projection is not None:
            logits = self.output_projection(x)
        else:
            # Weight tying: use the token embedding matrix as output projection.
            logits = F.linear(x, self.embed.weight)
        if not return_dict and not collect_diagnostics and not return_attn_weights:
            return logits
        internals = last_info.get("internals", {})
        diagnostics = dict(all_block_diagnostics[-1]) if all_block_diagnostics else {}
        if collect_diagnostics and len(all_block_diagnostics) > 1:
            diagnostics["all_blocks"] = all_block_diagnostics
        return {
            "logits": logits,
            "diagnostics": diagnostics,
            "attention_weights": last_attn,
            "gate_values": internals.get("gate"),
            "internals": internals,
        }


def build_ultron_model(config: UltronConfig | Dict[str, Any]) -> ULTRONCDFN:
    if isinstance(config, dict):
        config = UltronConfig.from_dict(config)
    return ULTRONCDFN(config)
