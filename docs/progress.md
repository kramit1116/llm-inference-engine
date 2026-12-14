# Progress

## Done
- Design (docs/design.md).
- M0 scaffold, benchmark harness. M1 model + loader, logits match transformers (4 random shapes, tol 1e-3).
- M2 tokenizer (equal to `tokenizers`), incremental detokenizer, chat template, sampler.
- M3 S1 naive and S2 KV cache, benchmark in results/s1_s2_kvcache.json, docs/kv-cache.md.

- M4 S3 static + S4 continuous batching with chunked prefill, benchmark in results/s3_s4_batching.json, docs/batching.md.

## Next
- M5: paged KV with block manager and preemption by recompute (S5).
- Kaggle kernel for real-weight checks (M1 logit match, tokenizer on real vocab) is not written yet.

## Known problems
- huggingface.co is blocked in the build session: real-weight checks run in Kaggle (design 3.1).
- Benchmarks have a single run per cell so far; add repeats when the harness is used for the final numbers.
- Model shapes in presets.py are from memory of the public SmolLM2 configs; verify in the Kaggle run.
