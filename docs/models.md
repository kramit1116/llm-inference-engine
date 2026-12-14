# Models, licences and checksums

| model | role | parameters | licence | source |
|---|---|---|---|---|
| SmolLM2-360M-Instruct | target | about 360M | Apache-2.0 | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| SmolLM2-135M-Instruct | draft for speculative decoding (same tokenizer) | about 135M | Apache-2.0 | `HuggingFaceTB/SmolLM2-135M-Instruct` |

`python scripts/download_weights.py --model smollm2-360m-instruct --dest weights` downloads `config.json`,
`model.safetensors`, `tokenizer.json`, `tokenizer_config.json` (and `generation_config.json` if present), writes
`SHA256SUMS` and `REVISION` next to them, and with `--verify DIR` compares against `DIR/<model>.sha256`.

**Status: pending.** The build session cannot reach huggingface.co, so the revision pin and the checksums have
not been recorded. The first run of `kaggle/real_checks` downloads the files, and copies `SHA256SUMS` and
`REVISION` into its output; those values then go into `REVISIONS` in the script and into `docs/checksums/`.
Until then a download uses `main` and is not reproducible. The shapes in `src/llmengine/presets.py` (used for
speed benchmarks with random weights) are written from the public configs and are checked against the real
`config.json` by the same run.

Weights are never committed (`.gitignore`); neither are datasets.
