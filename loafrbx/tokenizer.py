"""A deliberately simple word-and-punctuation tokenizer with Luau parity."""

from __future__ import annotations

from collections import Counter
import re
from typing import Iterable

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+(?:['’][A-Za-z0-9_]+)?|[^\w\s]", re.UNICODE)

SPECIAL_TOKENS = ("<PAD>", "<BOS>", "<EOS>", "<USER>", "<ASSISTANT>", "<UNK>")
PAD_ID, BOS_ID, EOS_ID, USER_ID, ASSISTANT_ID, UNK_ID = range(len(SPECIAL_TOKENS))


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower().replace("’", "'") for match in TOKEN_PATTERN.finditer(text)]


def build_vocabulary(texts: Iterable[str], size: int = 2048) -> tuple[list[str], dict[str, int]]:
    if size <= len(SPECIAL_TOKENS):
        raise ValueError("vocabulary size is too small")
    counts = Counter(token for text in texts for token in tokenize(text))
    learned = sorted(counts, key=lambda token: (-counts[token], token))
    tokens = list(SPECIAL_TOKENS) + learned[: size - len(SPECIAL_TOKENS)]
    return tokens, {token: index for index, token in enumerate(tokens)}


def encode(text: str, vocabulary: dict[str, int]) -> list[int]:
    return [vocabulary.get(token, UNK_ID) for token in tokenize(text)]


def decode(ids: Iterable[int], tokens: list[str]) -> str:
    words = [tokens[index] for index in ids if 0 <= index < len(tokens)]
    words = [word for word in words if not word.startswith("<")]
    text = " ".join(words)
    text = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", text)
    text = re.sub(r"([([{])\s+", r"\1", text)
    return text.strip()
