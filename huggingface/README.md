---
license: mit
library_name: pytorch
pipeline_tag: token-classification
language:
- en
tags:
- roblox
- luau
- keyword-extraction
- named-entity-recognition
- int8
datasets:
- OpenAssistant/oasst1
---

# Lexi-100K

Lexi-100K is a tiny English keyword and entity tagger trained with PyTorch and designed to run
entirely on Roblox servers in Luau. Runtime inference needs no HTTP requests, API keys, or external
AI service.

## Model details

- Parameters: **404,684**
- Architecture: 32-dimensional word and hashed character-ngram embeddings, a five-token context
  window, and a 64-neuron hidden layer
- Labels: `O`, `FOOD`, `GAME`, `ANIMAL`, `PERSON`, `PLACE`, `TIME`, `OBJECT`, `ITEM`, `ACTIVITY`,
  `EMOTION`, `OTHER`
- Roblox export: signed int8 tensors encoded as base64 Luau
- Runtime tensor size: approximately 405 KB
- Recommended confidence threshold: `0.75`

## Files

- `model.pt` — full PyTorch checkpoint
- `vocabulary.json` — learned 4,096-token vocabulary
- `metrics.json` — synthetic validation metrics
- `benchmark.json` — independent 80-case challenge benchmark
- `roblox-benchmark.json` — results measured in Roblox Studio server Luau
- `ModelWeights.lua` — directly embeddable int8/base64 Roblox weights

## Results

On the independent 80-case English challenge set, full-precision Python, dequantized int8 Python,
and the Roblox Luau runtime produced the same results at threshold `0.75`:

| Metric | Result |
| --- | ---: |
| Precision | 99.12% |
| Recall | 100% |
| F1 | 99.56% |
| Exact sentences | 79 / 80 |
| Type accuracy | 98.23% |
| Roblox average latency | 0.972 ms |
| Roblox throughput | ~1,029 inferences/s |

The challenge set is small and curated, so these numbers are not evidence of broad language
understanding. Unrepresented slang, languages other than English, unusual spelling, and concepts
outside the training domains can fail.

## Use

The complete training code, Luau inference runtime, server endpoint, tests, and UI are available in
the [GitHub repository](https://github.com/guus6457/Lexi-100K). You can also
[play or copy the Roblox experience](https://www.roblox.com/games/110947236477829/Lexi).

Python example after cloning the source repository:

```bash
pip install -e .
python -m lexi.predict "Alex ate sushi in Tokyo tonight"
```

Roblox usage:

```lua
local result = game.ReplicatedStorage.Remotes.AnalyzeText:InvokeServer(
    "Alex ate sushi in Tokyo tonight"
)
```

## Training data and limitations

Lexi combines deterministic, domain-specific generated examples with 10,000 short, safety-filtered
English prompts from [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1)
(Apache-2.0). OASST1 text is conservatively weak-labeled and is never treated as authoritative
keyword truth. The independent benchmark is excluded from all training paths.

Lexi is an experimental keyword tagger, not a moderation or safety system. Roblox text shown to
other players must still be filtered with Roblox `TextService`.
