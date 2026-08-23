"""A compact GRU causal language model optimized for sequential Luau inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class ModelConfig:
    vocab_size: int = 2048
    embedding_dim: int = 96
    hidden_dim: int = 192
    num_layers: int = 1
    max_tokens: int = 64


class LoafGRU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            config.embedding_dim,
            config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.output = nn.Linear(config.hidden_dim, config.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(input_ids)
        states, hidden = self.gru(embedded, hidden)
        return self.output(self.norm(states)), hidden

    def config_dict(self) -> dict[str, int]:
        return asdict(self.config)
