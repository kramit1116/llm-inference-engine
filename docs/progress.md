# Progress

## Done
- Design (docs/design.md).
- M0 scaffold, benchmark harness. M1 model + loader, logits match transformers (4 random shapes, tol 1e-3).
- M2 tokenizer (equal to `tokenizers`), incremental detokenizer, chat template, sampler.
- M3 S1 naive and S2 KV cache, benchmark in results/s1_s2_kvcache.json, docs/kv-cache.md.

- M4 S3 static + S4 continuous batching with chunked prefill, benchmark in results/s3_s4_batching.json, docs/batching.md.

- M5 paged KV (BlockManager, PagedKVCache, preemption by recompute), results/s5_paged.json, docs/paged-kv.md.

- M6 prefix caching (hash chain, refcounts, LRU), results/s6_prefix_cache.json, docs/prefix-caching.md.

- M7 int8/int4 quantization (quant.py), results/s7_quant_speed.json, docs/quantization.md. Quality numbers pending (needs real weights: benchmarks/s7_quant_quality.py).

- M8 speculative decoding (speculative.py), exactness tests, results/s8_speculative.json (random unrelated pair: overhead floor only), docs/speculative.md. Real acceptance pending (Kaggle).

- M9 server (src/llmengine/server): OpenAI API, SSE, cancellation, 429, fair queue, metrics, JSON logs, Dockerfile (not built here), docs/server.md.

- M10 (build part): offline and online CPU comparison with transformers (docs/benchmarks.md), real-weight check script and Kaggle kernels written (kaggle/real_checks, kaggle/vllm_compare; the scripts are tested on a tiny model), download script, README, CI workflow, demo transcript, design retrospective, interview notes (control repo).

## Next (measure stage)
- Submit kaggle/real_checks through jobs/ (kaggle-submit), collect, put raw files in results/, fill every "pending" in README and docs (logit match on real weights, int8/int4 quality, speculative acceptance, model revision pins and checksums into scripts/download_weights.py and docs/checksums/).
- Submit kaggle/vllm_compare (GPU). The GPU path of the engine has never run: fix what breaks (device placement in generate/speculative is CPU-only on purpose; the server and ContinuousEngine are plumbed).
- CI: green on claude/ci (run 49410750954: test + Docker image build and compose-style smoke). One of 3 daily pushes used on 2026-12-14.

## Known problems
- huggingface.co is blocked in the build session: real-weight checks run in Kaggle (design 3.1).
- Paged admission has no watermark: 52 preemptions in the S5 benchmark (documented).
- Most benchmarks are single runs; repeat them when producing final numbers.
- Model shapes in presets.py are from the public SmolLM2 configs; verified only by the Kaggle run.
- Offline batch-8 is 0.80x of transformers; the causes in docs/benchmarks.md are reasoned, not isolated.
