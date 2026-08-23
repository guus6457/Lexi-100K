# LoafRBX-1M checkpoint

This directory contains the reproducible full-precision training checkpoint and evaluation reports
for the Roblox-native LoafRBX generator used by the `Loaf Chat` tab.

## Files

- `model.pt`: PyTorch checkpoint with weights, model config, tokenizer vocabulary, and token map
- `vocabulary.json`: ordered 2,048-token vocabulary
- `manifest.json`: deterministic train/validation/test split counts
- `metrics.json`: held-out loss and perplexity
- `benchmark.json`: fixed-prompt response and CPU latency benchmark
- `quantization.json`: int8 export error report

SHA-256 for `model.pt`:

```text
b00d0be3ef9761361682fe50d0f28bce270f190e0119a359c9a0c1221685f36b
```

The 1.03 MB int8 runtime export is stored at
`roblox/src/server/LoafAI/ModelWeights.lua`. The PyTorch checkpoint is not needed by Roblox.

## Architecture and scope

- 759,296 parameters
- 2,048-token word-and-punctuation vocabulary
- 96-dimensional embeddings
- one 192-unit GRU layer
- 64-token training context
- 24-token default response limit
- test perplexity: 9.70

LoafRBX is a short cat-personality dialogue generator. It is not intended as a factual or general
assistant. The checkpoint was trained from `exnivo/loaflm-sft-60k`; review that dataset's license
terms before redistributing the weights outside this repository.
