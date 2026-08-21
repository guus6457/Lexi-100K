"""Merge adjacent token predictions into consumer-facing entity spans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .tokenization import Token


PERSON_PREVIOUS_MARKERS = frozenset({
    "with", "for", "called", "invite", "invited", "from", "to", "by",
})
PERSON_NEXT_MARKERS = frozenset({
    "played", "joined", "sent", "found", "bought", "ate", "baked", "dropped",
    "moved", "loves", "has", "invited", "said", "asked", "told",
})
OPEN_PERSON_CONFIDENCE = 0.86


def is_open_person_candidate(
    tokens: Sequence[Token],
    index: int,
    vocabulary: dict[str, int],
) -> bool:
    """Recognize an unseen proper name from capitalization and a strong person context.

    This deliberately contains no names. Known entity words stay under neural-model control.
    """
    token = tokens[index]
    if token.normalized in vocabulary or not token.text[:1].isupper():
        return False
    previous = tokens[index - 1].normalized if index > 0 else None
    following = tokens[index + 1].normalized if index + 1 < len(tokens) else None
    after_following = tokens[index + 2].normalized if index + 2 < len(tokens) else None
    return (
        previous in PERSON_PREVIOUS_MARKERS
        or following in PERSON_NEXT_MARKERS
        or (following, after_following) == ("is", "playing")
    )


@dataclass(frozen=True, slots=True)
class TaggedToken:
    token: Token
    label: str
    score: float
    confidence: float


@dataclass(frozen=True, slots=True)
class EntitySpan:
    text: str
    normalized: str
    start: int
    finish: int
    label: str
    score: float
    confidence: float


def merge_keyword_spans(
    text: str,
    tagged_tokens: Sequence[TaggedToken],
    threshold: float = 0.0,
) -> list[EntitySpan]:
    """Join same-type predictions separated only by whitespace.

    Token offsets stay zero-based and end-exclusive in Python. Confidence and
    keyword score use the span's least-confident token, matching Luau.
    """
    result: list[EntitySpan] = []
    for tagged in tagged_tokens:
        token = tagged.token
        if tagged.label == "O" or tagged.score < threshold:
            continue
        previous = result[-1] if result else None
        if (
            previous is not None
            and previous.label == tagged.label
            and text[previous.finish : token.start].isspace()
        ):
            result[-1] = EntitySpan(
                text=text[previous.start : token.finish],
                normalized=f"{previous.normalized} {token.normalized}",
                start=previous.start,
                finish=token.finish,
                label=previous.label,
                score=min(previous.score, tagged.score),
                confidence=min(previous.confidence, tagged.confidence),
            )
        else:
            result.append(
                EntitySpan(
                    text=token.text,
                    normalized=token.normalized,
                    start=token.start,
                    finish=token.finish,
                    label=tagged.label,
                    score=tagged.score,
                    confidence=tagged.confidence,
                )
            )
    return result
