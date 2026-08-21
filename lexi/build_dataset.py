"""Build persisted typed train, validation, and gold JSONL datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from collections import Counter

from .benchmark_cases import CASES
from .data import Example, generate_examples, keyword_label
from .external_data import load_external_examples
from .schema import LABELS
from .tokenization import tokenize


def _write_examples(path: Path, examples: list[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(
                json.dumps(
                    {
                        "text": example.text,
                        "tokens": [token.text for token in example.tokens],
                        "labels": [LABELS[label] for label in example.labels],
                        "source": example.source,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_examples(path: Path) -> list[Example]:
    """Load a persisted split and recreate tokenizer offsets deterministically."""
    examples: list[Example] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        tokens = tuple(tokenize(row["text"]))
        labels = tuple(LABELS.index(label) for label in row["labels"])
        if len(tokens) != len(labels):
            raise ValueError(f"token/label mismatch in {path}: {row['text']!r}")
        examples.append(Example(row["text"], tokens, labels, row["source"]))
    return examples


def _gold_examples() -> list[Example]:
    result = []
    for case in CASES:
        tokens = tuple(tokenize(case.text))
        expected = set(case.keywords)
        labels = tuple(keyword_label(token.normalized, expected) for token in tokens)
        result.append(Example(case.text, tokens, labels, source="gold_hand_authored"))
    return result


def build(
    output_dir: Path,
    external_path: Path,
    train_size: int,
    validation_size: int,
    external_limit: int,
    seed: int,
) -> dict[str, object]:
    train = generate_examples(train_size, seed)
    external = load_external_examples(external_path, external_limit, seed + 7)
    train.extend(external)
    random.Random(seed).shuffle(train)
    validation = generate_examples(validation_size, seed + 1)
    gold = _gold_examples()
    _write_examples(output_dir / "train.jsonl", train)
    _write_examples(output_dir / "validation.jsonl", validation)
    _write_examples(output_dir / "gold.jsonl", gold)
    counts = Counter(LABELS[label] for example in train for label in example.labels)
    manifest: dict[str, object] = {
        "schema_version": 2,
        "seed": seed,
        "labels": LABELS,
        "splits": {
            "train": len(train),
            "train_synthetic": train_size,
            "train_oasst1_weak": len(external),
            "validation": len(validation),
            "gold": len(gold),
        },
        "train_token_labels": dict(sorted(counts.items())),
        "leakage_policy": "gold cases are imported only after train and validation are complete",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--external", type=Path, default=Path("data/external/oasst1-short-en.jsonl")
    )
    parser.add_argument("--train-size", type=int, default=200_000)
    parser.add_argument("--validation-size", type=int, default=20_000)
    parser.add_argument("--external-limit", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    manifest = build(
        args.output,
        args.external,
        args.train_size,
        args.validation_size,
        args.external_limit,
        args.seed,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
