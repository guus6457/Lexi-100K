"""Train LoafRBX on the LoafLM SFT dataset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import ConversationDataset, all_text, load_conversations, split_name, write_manifest
from .model import LoafGRU, ModelConfig
from .tokenizer import build_vocabulary


def evaluate(model: LoafGRU, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    with torch.no_grad():
        for inputs, targets, mask in loader:
            inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
            logits, _ = model(inputs)
            losses = loss_fn(logits.transpose(1, 2), targets)
            total_loss += float((losses * mask).sum())
            total_tokens += int(mask.sum())
    return total_loss / max(1, total_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/loaflm-sft-60k.parquet"))
    parser.add_argument("--artifacts", type=Path, default=Path("models/loafrbx"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device_name = "mps" if args.device == "auto" and torch.backends.mps.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)

    conversations = load_conversations(args.data)
    splits = {
        name: [row for row in conversations if split_name(row) == name]
        for name in ("train", "validation", "test")
    }
    tokens, vocabulary = build_vocabulary(all_text(splits["train"]), size=2048)
    config = ModelConfig(vocab_size=len(tokens))
    datasets = {
        name: ConversationDataset(rows, vocabulary, config.max_tokens)
        for name, rows in splits.items()
    }
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=0,
        )
        for name, dataset in datasets.items()
    }

    model = LoafGRU(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    write_manifest(args.artifacts / "manifest.json", splits, len(tokens))
    started = time.perf_counter()
    best_validation = math.inf

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_tokens = 0
        for inputs, targets, mask in loaders["train"]:
            inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(inputs)
            losses = loss_fn(logits.transpose(1, 2), targets)
            loss = (losses * mask).sum() / mask.sum().clamp(min=1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float((losses.detach() * mask).sum())
            running_tokens += int(mask.sum())
        train_loss = running_loss / max(1, running_tokens)
        validation_loss = evaluate(model, loaders["validation"], device)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={validation_loss:.4f} "
            f"val_ppl={math.exp(min(20, validation_loss)):.2f}"
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(
                {
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "config": model.config_dict(),
                    "tokens": tokens,
                    "vocabulary": vocabulary,
                },
                args.artifacts / "model.pt",
            )

    checkpoint = torch.load(args.artifacts / "model.pt", map_location="cpu", weights_only=False)
    best = LoafGRU(ModelConfig(**checkpoint["config"]))
    best.load_state_dict(checkpoint["state_dict"])
    test_loss = evaluate(best.to(device), loaders["test"], device)
    report = {
        "parameters": sum(parameter.numel() for parameter in best.parameters()),
        "device": str(device),
        "epochs": args.epochs,
        "validation_loss": best_validation,
        "validation_perplexity": math.exp(min(20, best_validation)),
        "test_loss": test_loss,
        "test_perplexity": math.exp(min(20, test_loss)),
        "seconds": time.perf_counter() - started,
        "config": checkpoint["config"],
    }
    (args.artifacts / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.artifacts / "vocabulary.json").write_text(json.dumps(tokens, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
