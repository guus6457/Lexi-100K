"""Read LoafLM SFT parquet and create leakage-resistant deterministic splits."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .tokenizer import ASSISTANT_ID, BOS_ID, EOS_ID, PAD_ID, USER_ID, encode


@dataclass(frozen=True, slots=True)
class Conversation:
    id: str
    category: str
    messages: tuple[dict[str, str], ...]


def load_conversations(path: Path) -> list[Conversation]:
    table = pq.read_table(path, columns=["id", "category", "messages"])
    rows = table.to_pylist()
    return [
        Conversation(row["id"], row["category"], tuple(row["messages"]))
        for row in rows
    ]


def _prompt_key(conversation: Conversation) -> str:
    user_text = "\n".join(
        message["content"] for message in conversation.messages if message["role"] == "user"
    )
    return re.sub(r"\s+", " ", user_text.strip().lower())


def split_name(conversation: Conversation) -> str:
    bucket = int.from_bytes(hashlib.sha256(_prompt_key(conversation).encode()).digest()[:4]) % 1000
    if bucket < 900:
        return "train"
    if bucket < 950:
        return "validation"
    return "test"


def all_text(conversations: Iterable[Conversation]) -> Iterable[str]:
    for conversation in conversations:
        for message in conversation.messages:
            yield message["content"]


def encode_conversation(
    conversation: Conversation,
    vocabulary: dict[str, int],
    max_tokens: int,
) -> tuple[list[int], list[int]]:
    sequence = [BOS_ID]
    supervised = [False]
    for message in conversation.messages:
        role = message["role"]
        if role == "user":
            sequence.append(USER_ID)
            supervised.append(False)
            content = encode(message["content"], vocabulary)
            sequence.extend(content)
            supervised.extend([False] * len(content))
        elif role == "assistant":
            sequence.append(ASSISTANT_ID)
            supervised.append(False)
            content = encode(message["content"], vocabulary)
            sequence.extend(content)
            supervised.extend([True] * len(content))
            sequence.append(EOS_ID)
            supervised.append(True)
    sequence = sequence[: max_tokens + 1]
    supervised = supervised[: max_tokens + 1]
    return sequence, [int(value) for value in supervised]


class ConversationDataset(Dataset):
    def __init__(
        self,
        conversations: list[Conversation],
        vocabulary: dict[str, int],
        max_tokens: int,
    ) -> None:
        self.rows = [encode_conversation(row, vocabulary, max_tokens) for row in conversations]
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sequence, supervised = self.rows[index]
        inputs = sequence[:-1]
        targets = sequence[1:]
        mask = supervised[1:]
        padding = self.max_tokens - len(inputs)
        inputs = inputs + [PAD_ID] * padding
        targets = targets + [PAD_ID] * padding
        mask = mask + [0] * padding
        return (
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
            torch.tensor(mask, dtype=torch.bool),
        )


def write_manifest(path: Path, splits: dict[str, list[Conversation]], vocabulary_size: int) -> None:
    prompt_sets = {
        name: {_prompt_key(row) for row in rows}
        for name, rows in splits.items()
    }
    assert prompt_sets["train"].isdisjoint(prompt_sets["validation"])
    assert prompt_sets["train"].isdisjoint(prompt_sets["test"])
    manifest = {
        "splits": {name: len(rows) for name, rows in splits.items()},
        "unique_prompts": {name: len(keys) for name, keys in prompt_sets.items()},
        "vocabulary_size": vocabulary_size,
        "split_method": "sha256(normalized user turns), 90/5/5",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
