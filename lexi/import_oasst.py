"""Download and safety-filter short English OpenAssistant prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import urllib.request

import pyarrow.parquet as parquet

PARQUET_URL = (
    "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/"
    "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
URL_PATTERN = re.compile(r"(?:https?://|www\.|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b)", re.I)
PHONE_PATTERN = re.compile(r"(?:\+?\d[\d ()-]{7,}\d)")


def _safe_detoxify(detoxify: dict[str, float] | None) -> bool:
    if not detoxify:
        return False
    limits = {
        "toxicity": 0.05,
        "severe_toxicity": 0.005,
        "obscene": 0.03,
        "identity_attack": 0.01,
        "insult": 0.05,
        "threat": 0.01,
        "sexual_explicit": 0.01,
    }
    return all(float(detoxify.get(name, 1.0)) <= limit for name, limit in limits.items())


def import_prompts(cache_path: Path, output_path: Path, limit: int, seed: int) -> dict[str, int]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        print(f"downloading={PARQUET_URL}")
        urllib.request.urlretrieve(PARQUET_URL, cache_path)

    table = parquet.read_table(
        cache_path,
        columns=[
            "message_id", "text", "role", "lang", "review_result", "deleted", "synthetic",
            "detoxify",
        ],
    )
    candidates: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in table.to_pylist():
        text = " ".join((row["text"] or "").split())
        normalized = text.casefold()
        if row["role"] != "prompter" or row["lang"] != "en":
            continue
        if not row["review_result"] or row["deleted"] or row["synthetic"]:
            continue
        if not (4 <= len(text) <= 200) or not (2 <= len(text.split()) <= 32):
            continue
        if not _safe_detoxify(row["detoxify"]):
            continue
        if URL_PATTERN.search(text) or PHONE_PATTERN.search(text):
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        candidates.append(
            {
                "text": text,
                "source": "OpenAssistant/oasst1",
                "source_id": row["message_id"],
            }
        )

    random.Random(seed).shuffle(candidates)
    selected = candidates[:limit]
    with output_path.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"available": len(candidates), "selected": len(selected)}
    print(json.dumps(report, indent=2))
    print(f"output={output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/oasst1-train.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/external/oasst1-short-en.jsonl"))
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    import_prompts(args.cache, args.output, args.limit, args.seed)


if __name__ == "__main__":
    main()

