# Dataset sources

Lexi combines deterministic domain-specific examples with filtered public conversational text.

## OpenAssistant OASST1

- Dataset: `OpenAssistant/oasst1`
- Homepage: https://huggingface.co/datasets/OpenAssistant/oasst1
- License: Apache-2.0
- Usage: short, English, human-written prompter messages provide natural conversational structures
  for context augmentation. Original OpenAssistant labels are not treated as keyword labels.
- Filtering: reviewed, non-deleted, non-synthetic prompts; 2–32 words; at most 200 characters;
  low Detoxify scores; obvious URLs, email addresses, and phone-like strings removed.

Run `python3 -m lexi.import_oasst` to reproduce `external/oasst1-short-en.jsonl`. The cached
39 MB parquet shard is ignored by Git.

## Lexi-generated examples

`lexi.data` owns the typed keyword schema, domain lexicon, deterministic templates, noise
augmentation, and hard negatives. Public text is never accepted as authoritative keyword truth.
The gold benchmark in `lexi.benchmark_cases` is excluded from every training path.

