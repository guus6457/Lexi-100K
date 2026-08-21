"""Train, evaluate, save, and export Lexi in one command."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from .build_dataset import build as build_dataset, load_examples
from .data import Example, build_vocabulary
from .export_luau import export_model
from .model import KeywordTagger, ModelConfig, encode_examples
from .schema import LABELS, LABEL_TO_ID


def _metrics(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    predictions = torch.argmax(logits, dim=-1)
    truth = labels
    predictions = predictions[mask]
    truth = truth[mask]
    predicted_keyword = predictions != LABEL_TO_ID["O"]
    true_keyword = truth != LABEL_TO_ID["O"]
    tp = int((predicted_keyword & true_keyword).sum())
    fp = int((predicted_keyword & ~true_keyword).sum())
    fn = int((~predicted_keyword & true_keyword).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    accuracy = float((predictions == truth).float().mean())
    keyword_mask = true_keyword & predicted_keyword
    type_accuracy = float(
        (predictions[keyword_mask] == truth[keyword_mask]).float().mean()
    ) if bool(keyword_mask.any()) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "type_accuracy": type_accuracy,
    }


def train_model(
    train_examples: list[Example],
    validation_examples: list[Example],
    epochs: int,
    seed: int,
    batch_size: int,
) -> tuple[KeywordTagger, dict[str, int], dict[str, float]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    vocabulary = build_vocabulary(train_examples)
    config = ModelConfig()
    model = KeywordTagger(len(vocabulary), config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.0005)

    train_tensors = encode_examples(train_examples, vocabulary, config)
    validation_tensors = encode_examples(validation_examples, vocabulary, config)
    label_counts = torch.bincount(
        train_tensors[2][train_tensors[3]], minlength=len(LABELS)
    ).float()
    class_weights = torch.sqrt(label_counts.sum() / label_counts.clamp(min=1))
    class_weights /= class_weights.mean()
    class_weights = class_weights.clamp(0.25, 4.0)
    loss_function = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_examples))
        total_loss = 0.0
        for start in range(0, len(train_examples), batch_size):
            rows = permutation[start : start + batch_size]
            word_ids, ngram_ids, labels, mask = (tensor[rows] for tensor in train_tensors)
            # Occasionally hide the exact word ID so the model must also use character n-grams
            # and context. This materially improves unseen-word behavior.
            model_word_ids = word_ids.clone()
            word_dropout = (torch.rand_like(model_word_ids, dtype=torch.float32) < 0.08) & mask
            model_word_ids[word_dropout] = vocabulary["<UNK>"]
            optimizer.zero_grad(set_to_none=True)
            logits = model(model_word_ids, ngram_ids)
            loss_values = loss_function(logits.transpose(1, 2), labels)
            loss = (loss_values * mask).sum() / mask.sum()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(rows)

        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_tensors[0], validation_tensors[1])
            current = _metrics(validation_logits, validation_tensors[2], validation_tensors[3])
        print(
            f"epoch={epoch:02d} loss={total_loss / len(train_examples):.4f} "
            f"val_f1={current['f1']:.4f} precision={current['precision']:.4f} "
            f"recall={current['recall']:.4f} type_acc={current['type_accuracy']:.4f}"
        )

    return model, vocabulary, current


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-size", type=int, default=200_000)
    parser.add_argument("--validation-size", type=int, default=20_000)
    parser.add_argument("--external-limit", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--external", type=Path, default=Path("data/external/oasst1-short-en.jsonl")
    )
    parser.add_argument(
        "--luau-output", type=Path, default=Path("roblox/src/server/AI/ModelWeights.lua")
    )
    args = parser.parse_args()

    started = time.perf_counter()
    manifest = build_dataset(
        args.data_dir,
        args.external,
        args.train_size,
        args.validation_size,
        args.external_limit,
        args.seed,
    )
    print(json.dumps(manifest, indent=2))
    train_examples = load_examples(args.data_dir / "train.jsonl")
    validation_examples = load_examples(args.data_dir / "validation.jsonl")
    model, vocabulary, metrics = train_model(
        train_examples, validation_examples, args.epochs, args.seed, args.batch_size
    )
    args.artifacts.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocabulary": vocabulary,
            "config": asdict(model.config),
            "labels": LABELS,
        },
        args.artifacts / "model.pt",
    )
    export_model(model, vocabulary, args.luau_output)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    report = {
        **metrics,
        "parameters": parameter_count,
        "vocabulary_size": len(vocabulary),
        "training_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "external_examples": manifest["splits"]["train_oasst1_weak"],
        "labels": LABELS,
        "seconds": time.perf_counter() - started,
    }
    (args.artifacts / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.artifacts / "vocabulary.json").write_text(
        json.dumps(vocabulary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2))
    print(f"exported={args.luau_output}")


if __name__ == "__main__":
    main()
