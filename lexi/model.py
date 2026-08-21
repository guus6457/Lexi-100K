"""Tiny context-aware neural keyword tagger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn

from .data import Example
from .schema import LABELS
from .tokenization import ngram_bucket_ids


@dataclass(frozen=True, slots=True)
class ModelConfig:
    embedding_dim: int = 32
    hidden_dim: int = 64
    context_radius: int = 2
    ngram_buckets: int = 8192
    max_ngrams: int = 12
    max_tokens: int = 32
    label_count: int = len(LABELS)


class KeywordTagger(nn.Module):
    def __init__(self, vocabulary_size: int, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.word_embedding = nn.Embedding(vocabulary_size, self.config.embedding_dim, padding_idx=0)
        self.ngram_embedding = nn.Embedding(
            self.config.ngram_buckets, self.config.embedding_dim, padding_idx=0
        )
        context_width = self.config.context_radius * 2 + 1
        self.hidden = nn.Linear(self.config.embedding_dim * context_width, self.config.hidden_dim)
        self.dropout = nn.Dropout(0.15)
        self.output = nn.Linear(self.config.hidden_dim, self.config.label_count)
        self.token_output = nn.Linear(
            self.config.embedding_dim, self.config.label_count, bias=False
        )

    def forward(self, word_ids: Tensor, ngram_ids: Tensor) -> Tensor:
        word_vectors = self.word_embedding(word_ids)
        ngram_vectors = self.ngram_embedding(ngram_ids)
        ngram_mask = (ngram_ids != 0).unsqueeze(-1)
        ngram_sum = (ngram_vectors * ngram_mask).sum(dim=-2)
        ngram_count = ngram_mask.sum(dim=-2).clamp(min=1)
        token_vectors = word_vectors + ngram_sum / ngram_count

        zero = torch.zeros_like(token_vectors[:, :1, :])
        padded = torch.cat(
            [zero.repeat(1, self.config.context_radius, 1), token_vectors,
             zero.repeat(1, self.config.context_radius, 1)],
            dim=1,
        )
        windows = [padded[:, offset : offset + word_ids.shape[1], :] for offset in range(
            self.config.context_radius * 2 + 1
        )]
        context = torch.cat(windows, dim=-1)
        contextual = self.output(self.dropout(torch.relu(self.hidden(context))))
        lexical = self.token_output(token_vectors)
        return contextual + lexical


def encode_examples(
    examples: Sequence[Example],
    vocabulary: dict[str, int],
    config: ModelConfig,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch_size = len(examples)
    words = torch.zeros((batch_size, config.max_tokens), dtype=torch.long)
    ngrams = torch.zeros(
        (batch_size, config.max_tokens, config.max_ngrams), dtype=torch.long
    )
    labels = torch.zeros((batch_size, config.max_tokens), dtype=torch.long)
    mask = torch.zeros((batch_size, config.max_tokens), dtype=torch.bool)

    unknown = vocabulary["<UNK>"]
    for row, example in enumerate(examples):
        for column, token in enumerate(example.tokens[: config.max_tokens]):
            words[row, column] = vocabulary.get(token.normalized, unknown)
            buckets = ngram_bucket_ids(
                token.normalized, config.ngram_buckets, config.max_ngrams
            )
            if buckets:
                ngrams[row, column, : len(buckets)] = torch.tensor(buckets)
            labels[row, column] = example.labels[column]
            mask[row, column] = True
    return words, ngrams, labels, mask
