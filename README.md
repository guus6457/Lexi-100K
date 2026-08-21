# Lexi-100K

Lexi is a tiny neural keyword tagger that is trained with PyTorch and runs entirely on Roblox
servers in Luau. Runtime inference makes no HTTP requests and uses no external AI service.

[Play Lexi on Roblox](https://www.roblox.com/games/110947236477829/Lexi) ·
[Download the model weights](https://huggingface.co/exnivo/lexi-100k) ·
[MIT license](LICENSE)

The Roblox experience is open for copying, and this repository contains the complete Python
training pipeline, exported Luau model, server endpoint, tests, and Foundation/React demo UI.

The v2 model has 404,684 parameters and 12 token classes: ordinary text plus `FOOD`, `GAME`,
`ANIMAL`, `PERSON`, `PLACE`, `TIME`, `OBJECT`, `ITEM`, `ACTIVITY`, `EMOTION`, and `OTHER`.
It combines 32-dimensional word and hashed character-ngram embeddings, a five-token context
window, and a 64-neuron hidden layer. Weights are signed int8 values stored as base64 in Luau;
the generated module is about 658 KB and decodes to about 405 KB of tensor bytes.

## Train and inspect

```sh
python3 -m pip install -e .
python3 -m unittest discover -s tests -v
python3 -m lexi.train
python3 -m lexi.predict "I ate a banana today"
python3 -m lexi.benchmark
```

Training writes:

- `artifacts/model.pt` — Python checkpoint (ignored by Git)
- `artifacts/metrics.json` — validation metrics
- `artifacts/benchmark.json` — independent natural-phrase benchmark results
- `artifacts/benchmark-baseline.json` — result from the original overfit model
- `artifacts/vocabulary.json` — learned vocabulary
- `roblox/src/server/AI/ModelWeights.lua` — generated int8 Luau weights

Training rebuilds persisted splits with 200,000 deterministic typed examples, 10,000 conservatively
weak-labeled human-written OASST1 prompts, and 20,000 synthetic validation examples. The separate
80-case hand-authored benchmark is created only after those splits and is never used for training.

At threshold `0.75`, full-precision Python, dequantized int8 Python, and the real Roblox Luau
runtime all produce the same challenge-set result: `0.9956` F1, `1.0` recall, `0.9912` precision,
79/80 exact sentences, and `0.9823` type accuracy. The one keyword error is that `moment` in
“please wait a moment” is selected as `OTHER`. In Studio, 1,000 mixed inferences averaged
`0.972 ms` each (about 1,029 inferences/second), and all 10 Luau contract tests passed.

This benchmark is still a small, curated English test—not proof of general language understanding.
Unrepresented slang, other languages, unusual spelling, and concepts outside the included domains
can still fail. Add reviewed real player-language examples before using Lexi as a broad production
NLP system.

## Roblox layout

```text
ServerScriptService
├── LexiAI
│   ├── Tokenizer
│   ├── KeywordModel
│   └── ModelWeights
├── KeywordServer
└── UnitTestRunner (disabled)

ReplicatedStorage
└── Remotes
    └── AnalyzeText (created by KeywordServer)

StarterPlayer/StarterPlayerScripts
└── KeywordDemo

ServerStorage/UnitTest
├── RunUnitTest
└── Cases
```

The server accepts at most 200 bytes and 32 tokens, rate-limits each player, and returns token
scores, predicted types, and one-based character offsets. `KeywordDemo` is mounted through
ReactRoblox and Roblox's uploaded `FoundationProvider` Dark theme. It uses Foundation `View`,
`Text`, `TextInput`, `Button`, `Badge`, and `Empty` components plus BuilderIcons.
Its tracked entity nodes display all model categories: `FOOD`, `GAME`, `ANIMAL`, `PERSON`,
`PLACE`, `TIME`, `OBJECT`, `ITEM`, `ACTIVITY`, `EMOTION`, and `OTHER`. Each has a semantic
color, explicit type, percentage confidence, and interactive focus state. Selecting a node shows
its word, category, confidence, and character span in the analysis panel. Analysis text and entity
nodes animate into place, selected nodes use a short scale response, and the developer-only raw
response button opens the complete server result in a scrollable Foundation modal.
Ordinary sentences receive the Foundation “No keywords found” state.

The client expects `Foundation`, `React`, `ReactRoblox`, and `BuilderIcons` package aliases under
`ReplicatedStorage.Packages`, as installed in the Studio place.

Example result:

```lua
local result = game.ReplicatedStorage.Remotes.AnalyzeText:InvokeServer(
    "I ate a banana today"
)

-- result.keyword == "banana"
-- result.primaryKeyword.start == 9
-- result.primaryKeyword.finish == 14
-- result.primaryKeyword.type == "FOOD"
-- result.primaryKeyword.score is near 1
```

If user text will be shown to anyone other than the author, filter it with Roblox `TextService`
before displaying it. Keyword detection does not replace Roblox text filtering.

The `roblox/default.project.json` file can sync the project through Rojo. The same source can also
be inserted and tested through the Roblox Studio MCP integration.

## License and attribution

Lexi's original code and model artifacts are released under the [MIT License](LICENSE). The
filtered OpenAssistant prompts retain their Apache-2.0 source license; see [data/README.md](data/README.md)
for provenance and reproduction details. Roblox, Roblox Studio, Foundation, BuilderIcons, React,
and ReactRoblox are trademarks or dependencies of their respective owners and are not redistributed
by this repository.
