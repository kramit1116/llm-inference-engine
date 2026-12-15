# Models, licences and checksums

| model | role | parameters | licence | source |
|---|---|---|---|---|
| SmolLM2-360M-Instruct | target | about 360M | Apache-2.0 | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| SmolLM2-135M-Instruct | draft for speculative decoding (same tokenizer) | about 135M | Apache-2.0 | `HuggingFaceTB/SmolLM2-135M-Instruct` |

`python scripts/download_weights.py --model smollm2-360m-instruct --dest weights` downloads `config.json`,
`model.safetensors`, `tokenizer.json`, `tokenizer_config.json` (and `generation_config.json` if present), writes
`SHA256SUMS` and `REVISION` next to them, and with `--verify DIR` compares against `DIR/<model>.sha256`.

**Pinning.** The first Kaggle run (2026-12-15, `results/kaggle_real_checks_steps.json`) downloaded the files from `main` and
recorded their digests in `docs/checksums/`; a second run gave identical digests. Those digests are the pin: use
`--verify docs/checksums` and a changed upstream file fails the download. The commit that `main` pointed to was not
recorded (the script only wrote `@main`); it records the host's reported commit from now on. The shapes in
`src/llmengine/presets.py` were checked against the real `config.json` by the same run (logits agree to 1e-4, which they could not if
a shape were wrong).

Weights are never committed (`.gitignore`); neither are datasets.
