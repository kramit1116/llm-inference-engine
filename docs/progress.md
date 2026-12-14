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

## Next
- M10: CPU benchmark vs transformers (offline + online through the same client), Kaggle kernels (real-weight logit match, tokenizer on real vocab, quantization quality, speculative acceptance, vLLM comparison), docs/models.md + download script, README with diagram and screenshot/recording, CI on claude/ci.
- Kaggle kernel for real-weight checks (M1 logit match, tokenizer on real vocab) is not written yet.

## Known problems
- Paged admission has no watermark: 52 preemptions in the S5 benchmark (documented).
- huggingface.co is blocked in the build session: real-weight checks run in Kaggle (design 3.1).
- Benchmarks have a single run per cell so far; add repeats when the harness is used for the final numbers.
- Model shapes in presets.py are from memory of the public SmolLM2 configs; verify in the Kaggle run.
