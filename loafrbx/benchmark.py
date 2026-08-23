"""Benchmark generation quality proxies and CPU latency on a fixed prompt suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from .generate import generate, load_model
from .tokenizer import tokenize


PROMPTS = (
    "hello!", "what are you doing?", "tell me a joke", "i had a bad day",
    "do you like pizza?", "write a tiny story about a frog", "why is the sky blue?",
    "my friend ignored me", "what should we do today?", "good night",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/loafrbx/model.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/loafrbx/benchmark.json"))
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, checkpoint = load_model(args.model, torch.device("cpu"))
    samples, latencies = [], []
    for prompt_index, prompt in enumerate(PROMPTS):
        responses = []
        for run in range(args.runs):
            started = time.perf_counter()
            response = generate(model, checkpoint, prompt, seed=1000 + prompt_index * 31 + run)
            latencies.append((time.perf_counter() - started) * 1000)
            responses.append(response)
        samples.append({"prompt": prompt, "responses": responses})
    flat = [response for sample in samples for response in sample["responses"]]
    token_lists = [tokenize(response) for response in flat]
    report = {
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "prompts": len(PROMPTS), "generations": len(flat),
        "latency_ms": {"median": statistics.median(latencies),
            "p95": sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)],
            "mean": statistics.mean(latencies)},
        "non_empty_rate": sum(bool(tokens) for tokens in token_lists) / len(token_lists),
        "unique_response_rate": len(set(flat)) / len(flat),
        "mean_response_tokens": statistics.mean(map(len, token_lists)),
        "samples": samples,
        "notes": "Automatic metrics measure runtime/diversity, not factuality or instruction following.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
