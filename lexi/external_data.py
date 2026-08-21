"""Conservative weak labeling for filtered conversational source text."""

from __future__ import annotations

import json
from pathlib import Path
import random

from .data import Example, keyword_label
from .schema import LABEL_TO_ID
from .tokenization import tokenize

# These words carry grammar or conversational intent but are not content keywords by themselves.
STOPWORDS = frozenset(
    """
    a about after again all am an and any are as at be because been before being between both but
    by can could did do does doing down each even every few for from further get give go had has
    have having he her here hers herself him himself his how i if in into is it its itself just let
    like may me might more most much must my myself no nor not now of off on once only or other our
    ours ourselves out over own please really said same she should so some such than that the their
    theirs them themselves then there these they this those through to too under until up very was
    we were what when where which while who why will with would you your yours yourself yourselves
    tell explain write make show help use need want know think say see look find take put keep try
    also another instead exact detail step does done something anything everything conversation
    """.split()
)

COMMON_VERBS = frozenset(
    """
    ask become bring build call change check come create describe drop eat feel follow generate
    happen include join leave live mean move open order play prove read run send start stop talk
    understand visit wait walk work
    """.split()
)


def _candidate_score(words: list[str], index: int, surface: str) -> int:
    word = words[index]
    if word in STOPWORDS or word in COMMON_VERBS or len(word) < 4 or not word.isalpha():
        return -100
    score = 0
    if len(word) >= 6:
        score += 1
    if index > 0 and words[index - 1] in {
        "about", "called", "named", "using", "with", "game", "topic", "term", "property",
    }:
        score += 2
    if index > 0 and words[index - 1] in {"the", "a", "an", "my", "your", "this", "that"}:
        score += 1
    if index > 0 and surface[:1].isupper():
        score += 2
    if word.endswith(("tion", "ment", "ness", "ity", "ship", "ics", "ism", "ist")):
        score += 2
    if word.endswith(("ing", "ed", "ly")):
        score -= 1
    return score


def load_external_examples(path: Path, limit: int, seed: int) -> list[Example]:
    """Create low-noise typed examples from filtered prompts.

    Known Lexi concepts receive their domain type. At most two high-information unknown terms receive
    OTHER. The remaining conversational structure is labeled O, which is useful hard-negative data.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    random.Random(seed).shuffle(rows)
    examples: list[Example] = []
    for row in rows[:limit]:
        text = row["text"]
        tokens = tuple(tokenize(text))
        words = [token.normalized for token in tokens]
        labels = [keyword_label(word) for word in words]
        candidates = sorted(
            (
                (_candidate_score(words, index, token.text), index)
                for index, token in enumerate(tokens)
                if labels[index] == LABEL_TO_ID["O"]
            ),
            reverse=True,
        )
        added = 0
        for score, index in candidates:
            if score < 2 or added >= 2:
                break
            labels[index] = LABEL_TO_ID["OTHER"]
            added += 1
        examples.append(Example(text, tokens, tuple(labels), source="oasst1_weak"))
    return examples

