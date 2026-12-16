# llm-inference-engine

[![CI](https://github.com/kramit1116/llm-inference-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kramit1116/llm-inference-engine/actions/workflows/ci.yml)

A small LLM inference engine written from scratch to show how serving works: a Llama-family model with its own
attention, RoPE, normalisation, sampler and byte-level BPE tokenizer (PyTorch is used for tensors only), and the
serving techniques that make real engines fast, added one at a time, each with a test that proves it does not
change the output and a benchmark that shows what it buys. An OpenAI-compatible server sits on top.

It is a teaching and portfolio project. It is not fast: it has no custom kernels, and being slower than vLLM is
expected (see `docs/benchmarks.md`).

**What has and has not been measured.** The build session had no Hugging Face and no GPU. Speed numbers below were
measured on a 4-core CPU with random weights of the SmolLM2 shapes (speed does not depend on weight values). Everything
that needs the real weights (logit match, quantization quality, speculative acceptance) was measured in a private
Kaggle CPU kernel on 2026-12-15 (`kaggle/real_checks`, raw files `results/real_checks_*.json`, `results/s7_quant_quality_real.json`,
`results/s8_speculative_real.json`). The GPU comparison with vLLM was **not obtained**: vLLM would not start on the Kaggle T4. No pending number is guessed.

## Quickstart

```
python -m venv .venv && . .venv/bin/activate
pip install torch                       # CPU is enough
pip install -e ".[server,dev]"
make check                               # lint, types, 200+ tests (about a minute)

python scripts/make_tiny_model.py weights/tiny     # random weights, no extra packages: output text is meaningless
python -m llmengine.server --model-dir weights/tiny --kv-blocks 64 --prefix-cache
curl localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt":"Hello","max_tokens":8,"temperature":0}'
```

Real model: `python scripts/download_weights.py --model smollm2-360m-instruct --dest weights --verify docs/checksums` (needs access to
huggingface.co), then `--model-dir weights/smollm2-360m-instruct`. With Docker:
`docker compose up` (a model directory must exist first: it mounts `./weights/tiny` by default, so run
`scripts/make_tiny_model.py` or point `MODEL_DIR` at a downloaded model; with neither, the container exits with a
message saying so). A captured session with the tiny model (streaming, health,
metrics, the JSON request log) is in `docs/demo-transcript.txt`.

## Architecture

```
 OpenAI-compatible HTTP server (FastAPI, SSE streaming)             src/llmengine/server/app.py
   | admission: queue limits (429), per-tenant deficit round-robin, cancel on disconnect   scheduler.py
   v
 engine thread: continuous batching, chunked prefill, preemption   src/llmengine/batching.py
   |    block manager: paged KV blocks, ref counts, prefix hash chain, LRU          kvcache.py
   v
 model: embedding, RMSNorm, RoPE, GQA attention over a cache, SwiGLU, tied head     model.py layers.py
   +-- sampler (temperature, top-k, top-p, per-request seeds)                       sampler.py
   +-- tokenizer (own byte-level BPE), incremental detokenizer, chat template       tokenizer.py chat.py
   +-- weight-only int8 / int4 (quant.py), speculative decoding (speculative.py)
```

## The techniques, with the numbers from this code

All CPU figures: 4 threads, fp32, random weights, single runs unless noted; raw files in `results/`.
Each step is tested to give the same tokens as the step before it.

| step | what | measured | write-up |
|---|---|---|---|
| S1 to S2 | recompute everything, then a KV cache | cache is 2.8x to 15x faster as the prompt grows from 32 to 512 tokens (360M shapes) | `docs/kv-cache.md` |
| S3 to S4 | static batches, then continuous batching with chunked prefill | at 4 req/s: p95 latency 4.5 s to 2.8 s and p95 time to first token 2.7 s to 0.3 s (135M shapes) | `docs/batching.md` |
| S5 | paged KV with preemption by recompute | 12 concurrent requests instead of 2 in the same memory; the gather costs 9% to 45% per step; 52 preemptions show the policy needs a watermark | `docs/paged-kv.md` |
| S6 | prefix caching | with a shared 256-token system prompt, 87% of prompt tokens come from the cache and p50 TTFT drops from 6.2 s to 0.16 s; no gain, and no real loss, without sharing | `docs/prefix-caching.md` |
| S7 | int8 / int4 weights | memory 1,447 MB to 505 MB (int8) and 364 MB (int4); **decoding is slower on CPU** (1.9x and 4.3x) because weights are expanded on every token. Perplexity on 4,096 tokens of real text (360M): fp32 17.84, int8 17.84 (greedy agreement 98%), int4 group 128 23.15 (agreement 70%) | `docs/quantization.md` |
| S8 | speculative decoding with exact rejection sampling | exactness is tested (distribution tests, greedy equality). With SmolLM2-135M drafting for 360M on CPU the acceptance is 44% to 63%, and it is still **slower** than the target alone (0.72x to 0.84x): the draft is not cheap enough relative to the target at this size. Random unrelated models give the overhead floor of 0.28x to 0.49x | `docs/speculative.md` |
| server | OpenAI API, SSE, cancellation, 429, fairness, metrics | tested end to end with the `openai` client | `docs/server.md` |

Against `transformers` on CPU (`docs/benchmarks.md`): offline, batch 1 is the same speed (17.0 against 16.5
tok/s) and batch 8 is 20% slower (48.8 against 60.9 tok/s). Online, on one Poisson trace through the same
client, our server delivers 25.2 and 44.6 tok/s at 1 and 3 requests per second against 15.4 and 17.3 for a plain
one-request-at-a-time transformers server. That baseline is deliberately simple; the comparison shows what
batching and scheduling are worth, not that this engine beats a tuned server.

### Real-weight checks (SmolLM2-360M and 135M, Kaggle CPU, fp32)

| check | 360M | 135M |
|---|---|---|
| max absolute logit difference against `transformers` (211 positions) | 5.4e-5 | 1.5e-4 |
| argmax agreement with `transformers` | 100% | 100% |
| tokenizer equals `tokenizers` on 10 texts | yes | yes |
| chat template equals the reference rendering | yes | yes |
| greedy generation identical to `transformers` (32 new tokens, 5 prompts) | 5 of 5 | 5 of 5 |

An earlier version of the greedy check forced the reference to produce 32 tokens (`min_new_tokens=32`), which forbids the end token,
so prompts whose greedy decoding wants to stop showed up as 3 of 5 and 4 of 5 "differences" although the logits were equal
(1.5e-5 at the first differing position). The check now lets both sides stop at the end token (`benchmarks/real_weight_checks.py`);
the rerun on 2026-12-15 (commit 0b5a001) gives 5 of 5 identical for both models.

### GPU (Tesla T4)

`results/gpu_online_ours_vs_transformers_t4.json`: at 2 and 6 requests per second the engine delivers 54 and 108 tokens/s, against 23 for
serial transformers, with the same logits. vLLM could not be started in this environment yet (`docs/benchmarks.md`).

### Still pending

| item | how |
|---|---|
| ours against vLLM on a T4 | not measured: `kaggle/vllm_compare` ran three times; the engine ran on the GPU, vLLM did not start (`results/vllm_attempts_run2.json`), and the last rerun returned no files |

## How correctness is checked

- Logits of random tiny models of four shapes (MHA, two GQA ratios, tied and untied head) against `transformers`,
  tolerance 1e-3 in fp32 (`tests/test_model_logits.py`).
- Tokenizer equal to the `tokenizers` library on a mixed corpus; chat templates equal to `transformers`.
- Every scheduling and memory technique (batching, paging, preemption, prefix cache, speculative greedy) gives the
  same tokens as running each request alone; seeded sampling is independent of batch mates.
- Speculative sampling: the emitted distribution equals the target's in a 40,000-trial test.
- Server: real uvicorn, official client; disconnects free KV blocks; 429 under overload; two-tenant flood.

Verified in CI: [run on main](https://github.com/kramit1116/llm-inference-engine/actions/runs/49739569999) (tests, plus the Docker image build and a compose-style smoke check).

## Limitations

- Llama-architecture models with a byte-level BPE tokenizer only. No rope scaling, no sliding window, no
  tensor parallelism.
- No fused kernels: quantized and paged paths pay extra copies, so they save memory but lose speed here.
- One engine thread, one process. `n > 1`, logprobs, tool calls and authentication are not implemented.
- Speed numbers come from one 4-core machine with random weights and mostly single runs; treat differences of
  10% as noise. Text quality of the engine has not been evaluated on real weights yet.
- The GPU code path has never run on a GPU.

## Layout

`src/llmengine/` the engine; `src/llmengine/server/` the API; `tests/` unit, integration and end-to-end tests;
`benchmarks/` one script per result; `results/` raw JSON with date, commit, hardware and thread count;
`docs/` design and one write-up per technique; `kaggle/` the pending real-weight and GPU kernels; `scripts/`
download and demo-model scripts.

MIT licence, Amit Kumar Verma.
