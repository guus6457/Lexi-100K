"""Evaluate Lexi against hand-authored phrases excluded from training."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from .benchmark_cases import CASES, BenchmarkCase
from .data import Example, keyword_label
from .model import KeywordTagger, ModelConfig, encode_examples
from .schema import LABELS, LABEL_TO_ID
from .spans import OPEN_PERSON_CONFIDENCE, is_open_person_candidate
from .tokenization import tokenize


def evaluate(model_path: Path, threshold: float = 0.5) -> dict[str, object]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config = ModelConfig(**checkpoint["config"])
    model = KeywordTagger(len(checkpoint["vocabulary"]), config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    examples = []
    for case in CASES:
        tokens = tuple(tokenize(case.text, config.max_tokens))
        expected = set(case.keywords)
        expected_types = dict(zip(case.keywords, case.types, strict=True)) if case.types else None
        labels = tuple(
            keyword_label(token.normalized, expected, expected_types) for token in tokens
        )
        examples.append(Example(case.text, tokens, labels))
    word_ids, ngram_ids, labels, mask = encode_examples(
        examples, checkpoint["vocabulary"], config
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(word_ids, ngram_ids), dim=-1)
    predicted_labels = torch.argmax(probabilities, dim=-1)
    scores = 1.0 - probabilities[..., LABEL_TO_ID["O"]]
    for row, example in enumerate(examples):
        for column, _ in enumerate(example.tokens):
            if (
                int(predicted_labels[row, column])
                in {LABEL_TO_ID["O"], LABEL_TO_ID["OTHER"]}
                and is_open_person_candidate(
                    example.tokens, column, checkpoint["vocabulary"]
                )
            ):
                predicted_labels[row, column] = LABEL_TO_ID["PERSON"]
                scores[row, column] = OPEN_PERSON_CONFIDENCE

    totals = {
        "tp": 0, "fp": 0, "fn": 0, "exact": 0, "primary": 0,
        "positive": 0, "typed_correct": 0, "typed_total": 0,
    }
    category_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "cases": 0, "exact": 0}
    )
    failures = []
    for row, (case, example) in enumerate(zip(CASES, examples, strict=True)):
        expected = set(case.keywords)
        predicted_by_word = {
            token.normalized: int(predicted_labels[row, column])
            for column, token in enumerate(example.tokens)
            if int(predicted_labels[row, column]) != LABEL_TO_ID["O"]
            and float(scores[row, column]) >= threshold
        }
        predicted = set(predicted_by_word)
        tp = len(predicted & expected)
        fp = len(predicted - expected)
        fn = len(expected - predicted)
        exact = predicted == expected
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["exact"] += int(exact)
        for column, token in enumerate(example.tokens):
            if token.normalized in expected and token.normalized in predicted_by_word:
                totals["typed_total"] += 1
                totals["typed_correct"] += int(
                    predicted_by_word[token.normalized] == int(labels[row, column])
                )
        category = category_totals[case.category]
        category["tp"] += tp
        category["fp"] += fp
        category["fn"] += fn
        category["cases"] += 1
        category["exact"] += int(exact)

        primary = None
        predicted_columns = [
            column
            for column, token in enumerate(example.tokens)
            if token.normalized in predicted_by_word
        ]
        if predicted_columns:
            best_column = max(predicted_columns, key=lambda column: float(scores[row, column]))
            primary = example.tokens[best_column].normalized
        if expected:
            totals["positive"] += 1
            totals["primary"] += int(primary in expected)

        if not exact:
            ranked = sorted(
                (
                    {
                        "word": token.normalized,
                        "type": LABELS[int(predicted_labels[row, column])],
                        "score": round(float(scores[row, column]), 4),
                    }
                    for column, token in enumerate(example.tokens)
                ),
                key=lambda item: item["score"],
                reverse=True,
            )
            failures.append(
                {
                    "category": case.category,
                    "text": case.text,
                    "expected": sorted(expected),
                    "predicted": sorted(predicted),
                    "scores": ranked,
                }
            )

    precision = totals["tp"] / max(1, totals["tp"] + totals["fp"])
    recall = totals["tp"] / max(1, totals["tp"] + totals["fn"])
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    summary = {
        "cases": len(CASES),
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "sentence_exact_accuracy": totals["exact"] / len(CASES),
        "primary_accuracy": totals["primary"] / max(1, totals["positive"]),
        "type_accuracy": totals["typed_correct"] / max(1, totals["typed_total"]),
        "true_positives": totals["tp"],
        "false_positives": totals["fp"],
        "false_negatives": totals["fn"],
    }
    categories = {}
    for name, values in sorted(category_totals.items()):
        category_precision = values["tp"] / max(1, values["tp"] + values["fp"])
        category_recall = values["tp"] / max(1, values["tp"] + values["fn"])
        categories[name] = {
            **values,
            "precision": category_precision,
            "recall": category_recall,
            "exact_accuracy": values["exact"] / values["cases"],
        }
    return {"summary": summary, "categories": categories, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.pt"))
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark.json"))
    args = parser.parse_args()
    result = evaluate(args.model, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"failures={len(result['failures'])}")
    for failure in result["failures"][:12]:
        print(
            f"FAIL {failure['text']!r} expected={failure['expected']} "
            f"predicted={failure['predicted']}"
        )


if __name__ == "__main__":
    main()
