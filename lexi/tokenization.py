"""Tokenizer and hashing shared conceptually with the Luau runtime."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+(?:['’][A-Za-z0-9_]+)?")
FNV_OFFSET = 2_166_136_261
FNV_PRIME = 16_777_619


@dataclass(frozen=True, slots=True)
class Token:
    text: str
    normalized: str
    start: int
    finish: int


def tokenize(text: str, max_tokens: int = 32) -> list[Token]:
    """Return tokens with zero-based, end-exclusive character offsets."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")

    result: list[Token] = []
    for match in TOKEN_PATTERN.finditer(text):
        if len(result) >= max_tokens:
            break
        surface = match.group(0)
        result.append(Token(surface, surface.lower().replace("’", "'"), match.start(), match.end()))
    return result


def fnv1a_32(value: str) -> int:
    """Hash ASCII text exactly like the Luau implementation."""
    result = FNV_OFFSET
    for byte in value.encode("utf-8"):
        result ^= byte
        result = (result * FNV_PRIME) & 0xFFFF_FFFF
    return result


def character_ngrams(word: str, sizes: Iterable[int] = (3, 4), limit: int = 16) -> list[str]:
    bounded = f"^{word}$"
    result: list[str] = []
    for size in sizes:
        for start in range(max(0, len(bounded) - size + 1)):
            result.append(bounded[start : start + size])
            if len(result) >= limit:
                return result
    return result


def ngram_bucket_ids(word: str, bucket_count: int, limit: int = 16) -> list[int]:
    """Return 1-based hash buckets; bucket zero is reserved for padding."""
    if bucket_count < 2:
        raise ValueError("bucket_count must be at least 2")
    return [1 + fnv1a_32(ngram) % (bucket_count - 1) for ngram in character_ngrams(word, limit=limit)]

