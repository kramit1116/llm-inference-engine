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

## Review round 1 (fix stage)
- 1 (high): ids, seeds and pool size validated at the HTTP layer; a request the engine refuses fails alone; once the
  engine thread is dead, submit() answers 503 and queued jobs are released; Docker health check uses /readyz.
- 2: heap-based BPE (equal to the old one on 1,500 random words and to `tokenizers`), prompt character bound, 413 for big
  bodies, tokenizing in a thread.
- 3: non-streaming disconnect is detected every 0.25 s and cancels the job.
- 4: `make_tiny_model.py` needs no `transformers`, compose defaults to `./weights/tiny`, an empty model directory gives
  a clear message, README says a model directory must exist first.

## Next (measure stage)
- Submit kaggle/real_checks through jobs/ (kaggle-submit), collect, put raw files in results/, fill every "pending" in README and docs (logit match on real weights, int8/int4 quality, speculative acceptance, model revision pins and checksums into scripts/download_weights.py and docs/checksums/).
- Submit kaggle/vllm_compare (GPU). The GPU path of the engine has never run: fix what breaks (device placement in generate/speculative is CPU-only on purpose; the server and ContinuousEngine are plumbed).
- CI: green on claude/ci (run 49410750954: test + Docker image build and compose-style smoke). One of 3 daily pushes used on 2026-12-14.

## Measure stage log
- Run 1 (kernels real-checks, vllm-compare): everything that needed the tokenizer failed with `unsupported pre-tokenizer
  'Digits'` (SmolLM2 puts a Digits pre-tokenizer before ByteLevel). Fixed in tokenizer.py with a test against `tokenizers`
  (and checked on the real SmolLM2-360M tokenizer.json). vLLM venvs failed because Kaggle's python has no ensurepip:
  now virtualenv. Server stderr is now kept when the compare server dies.
- Kernels resubmitted (job branches claude/job-llm-inference-engine-5 real_checks, -6 vllm_compare). Next: collect, put raw
  files in results/, fill every pending, fix what the GPU path breaks.
- Real-shape CPU comparison from run 1 (360M, 1 vs 8 sequences): 0.99x and 0.76x of transformers; to be saved in results/.

- Run 3 (2026-12-15 ~05:00): real-checks kernel collected: logits, tokenizer, chat template and greedy (5 of 5) match on
  real weights; int8/int4 quality and speculative acceptance saved in results/ and in README/docs. vLLM kernel
  (llm-engine-vllm-compare, rerun with pins) collect job -15 pending; when it lands, save the raw file as
  results/vllm_compare_t4.json, fill README "Still pending" and docs/benchmarks.md.

## Known problems
- huggingface.co is blocked in the build session: real-weight checks run in Kaggle (design 3.1).
- Paged admission has no watermark: 52 preemptions in the S5 benchmark (documented).
- Most benchmarks are single runs; repeat them when producing final numbers.
- Model shapes in presets.py are from the public SmolLM2 configs; verified only by the Kaggle run.
- Offline batch-8 is 0.80x of transformers; the causes in docs/benchmarks.md are reasoned, not isolated.

- Run 4 (2026-12-15): vLLM rerun collected twice (jobs -15, -16): state complete, no files. Recorded as not measured in README and docs/benchmarks.md; measure stage closed.

## Fix round 2 (review after measure)

- R2-1 fixed: `SpecStats.rejections` and `per_position_acceptance`; the benchmark's formula column uses it; docs/speculative.md no longer blames clustering and shows only measured columns (the recorded run predates the counter; rerun pending); regression test in tests/test_speculative.py.
- R2-2 fixed in words (docs/benchmarks.md): GPU throughput is bound by the offered load.
- R2-3 fixed: README download command has `--verify docs/checksums`.
- R2-4 fixed: divergence index defaults to the shorter length.
