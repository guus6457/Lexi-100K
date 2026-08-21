"""Run the saved Python model against a sentence."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import Example
from .model import KeywordTagger, ModelConfig, encode_examples
from .schema import LABELS, LABEL_TO_ID
from .spans import (
    OPEN_PERSON_CONFIDENCE,
    TaggedToken,
    is_open_person_candidate,
    merge_keyword_spans,
)
from .tokenization import tokenize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.pt"))
    args = parser.parse_args()
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    config = ModelConfig(**checkpoint["config"])
    model = KeywordTagger(len(checkpoint["vocabulary"]), config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    tokens = tuple(tokenize(args.text, config.max_tokens))
    example = Example(args.text, tokens, (0,) * len(tokens))
    words, ngrams, _, mask = encode_examples([example], checkpoint["vocabulary"], config)
    with torch.no_grad():
        probabilities = torch.softmax(model(words, ngrams), dim=-1)[0]
    tagged = []
    for index, token in enumerate(tokens):
        label_index = int(torch.argmax(probabilities[index]))
        fallback_person = (
            label_index in {LABEL_TO_ID["O"], LABEL_TO_ID["OTHER"]}
            and is_open_person_candidate(tokens, index, checkpoint["vocabulary"])
        )
        tagged.append(
            TaggedToken(
                token=token,
                label="PERSON" if fallback_person else LABELS[label_index],
                score=(
                    OPEN_PERSON_CONFIDENCE
                    if fallback_person
                    else 1.0 - float(probabilities[index, LABEL_TO_ID["O"]])
                ),
                confidence=(
                    OPEN_PERSON_CONFIDENCE
                    if fallback_person
                    else float(probabilities[index, label_index])
                ),
            )
        )
    spans = sorted(merge_keyword_spans(args.text, tagged), key=lambda span: span.score, reverse=True)
    for span in spans:
        print(f"{span.text:20s} {span.label:10s} {span.score:.4f}")


if __name__ == "__main__":
    main()
