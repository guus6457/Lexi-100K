"""Run the saved Python model against a sentence."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import Example
from .model import KeywordTagger, ModelConfig, encode_examples
from .schema import LABELS, LABEL_TO_ID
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
    ranked = sorted(
        (
            (
                token.text,
                LABELS[int(torch.argmax(probabilities[index]))],
                1.0 - float(probabilities[index, LABEL_TO_ID["O"]]),
            )
            for index, token in enumerate(tokens)
        ),
        key=lambda item: item[2],
        reverse=True,
    )
    for word, label, score in ranked:
        print(f"{word:20s} {label:10s} {score:.4f}")


if __name__ == "__main__":
    main()
