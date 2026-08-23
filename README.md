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
86-case hand-authored benchmark is created only after those splits and is never used for training.

At threshold `0.75`, full-precision Python, dequantized int8 Python, and the real Roblox Luau
runtime all produce the same challenge-set result: about `0.9962` F1, `1.0` recall, `0.9924`
precision, 85/86 exact sentences, and `0.9769` type accuracy. The one keyword error is that `moment` in
“please wait a moment” is selected as `OTHER`. In Studio, 1,000 mixed inferences averaged
`1.523 ms` each (about 657 inferences/second), and all 11 Luau contract tests passed.

Unseen capitalized names are not stored in a name database. A conservative open-name fallback uses
strong person contexts such as “Guus played …” or “with Sanne” only when the neural vocabulary does
not know the token; known entities such as `Banana` remain under the neural model's type prediction.

This benchmark is still a small, curated English test—not proof of general language understanding.
Unrepresented slang, other languages, unusual spelling, and concepts outside the included domains
can still fail. Add reviewed real player-language examples before using Lexi as a broad production
NLP system.

## Train and inspect LoafRBX

The repository also includes the complete generator training pipeline and its actual checkpoint:

```sh
# Save the loaflm-sft-60k parquet as data/raw/loaflm-sft-60k.parquet first.
python3 -m loafrbx.train
python3 -m loafrbx.generate "tell me a joke"
python3 -m loafrbx.benchmark
python3 -m loafrbx.export_luau
```

`models/loafrbx/model.pt` is the 2.9 MB full-precision PyTorch checkpoint. Training writes its
metrics, vocabulary, and split manifest beside it. Export writes the 1.03 MB int8 Roblox payload to
`roblox/src/server/LoafAI/ModelWeights.lua`. See the
[LoafRBX checkpoint card](models/loafrbx/README.md) for architecture, benchmark, checksum, and scope.

## Roblox layout

```text
ServerScriptService
├── LexiAI
│   ├── Tokenizer
│   ├── KeywordModel
│   └── ModelWeights
├── LoafAI
│   ├── LoafModel
│   └── ModelWeights
├── KeywordServer
└── UnitTestRunner (disabled)

ReplicatedStorage
└── Remotes
    ├── AnalyzeText (created by KeywordServer)
    └── GenerateText (created by KeywordServer)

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
The interface is divided into dedicated `Entities` and `Loaf Chat` tabs. The chat tab has a
scrolling conversation transcript, distinct user/assistant bubbles, Enter-to-send, loading and
error feedback, and persistent history while switching tabs. It is powered by the 759,296-parameter
LoafRBX GRU. Generated responses, seed, inference time, execution location, and model metadata are
returned by `GenerateText` and remain available through the raw-response modal. Generation performs
no HTTP request and runs entirely inside the Roblox server.
Adjacent same-type predictions are merged into complete spans such as `New York`; raw `tokens`
remain available for inspection. Python and Luau also normalize curly apostrophes identically.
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
