# Design

Status: written before any code (2026-12-14). The build updates it when a decision changes, and section 10
records what failed.

## 1. The problem

Serving a language model well is mostly not about the model. It is about memory (the KV cache), scheduling
(which requests run in each step), and doing less work (caching shared prefixes, smaller weights, guessing tokens
with a cheaper model). Engines like vLLM do all of this, but their code is large and fast-moving.

This project builds a small inference engine from scratch, one technique at a time, and measures what each
technique buys. It is a teaching and portfolio build: it shows that the owner understands how serving works and
can measure it honestly. It does not try to beat vLLM, and the README says that being slower is expected.

Fixed assumptions:

- One open model family under 1B parameters, loaded from safetensors. PyTorch is used for tensors and standard
  tensor ops only: attention, RoPE, normalisation, sampling, KV management and the tokenizer are our code.
- Primary target is CPU (the session). GPU runs happen on a Kaggle T4 through `jobs/`.
- No keys. Every test runs from a fresh clone without downloading weights (section 3.1).
- Being correct first: each optimisation has a test that its output equals the plain path's output.

## 2. The rules that shape everything

1. **Correctness is defined by the reference.** Our model's logits must match Hugging Face `transformers` for the
   same weights and tokens, within a stated tolerance. Every later technique must give the same tokens as the
   plain KV-cache path under greedy decoding (and the same distribution under sampling, for speculative
   decoding).
2. **One step, one benchmark.** Each technique lands with a benchmark run by the same harness, against the step
   before it, saved to `results/` and explained in `docs/<technique>.md`.
3. **Same client for every server.** Online benchmarks drive our server, a `transformers`-based baseline and
   vLLM through the same OpenAI-compatible client and the same request trace, so numbers are comparable.
4. **Random weights for speed, real weights for quality.** Speed depends on shapes, not on weight values, so CPU
   speed benchmarks may use a randomly initialised model with the exact shapes of the real one, clearly
   labelled. Quality numbers (logit match on real weights, quantization loss, speculative acceptance) need real
   weights and run where those can be downloaded.

## 3. Architecture

```
 OpenAI-compatible HTTP server (FastAPI, SSE streaming)
   | admission: queue limit (429), per-tenant fair queue, cancellation on disconnect
   v
 engine loop (one thread) ── scheduler: continuous batching, chunked prefill, preemption
   |                          |
   |                          +-- block manager: paged KV blocks, free list, ref counts, prefix-hash cache
   v
 model runner ── our Llama-family model: embedding, RMSNorm, RoPE, GQA attention over paged KV,
   |             SwiGLU MLP, tied LM head; weights fp32 / fp16 / int8 / int4
   +-- sampler: temperature, top-k, top-p, seeds per request; speculative verify
   +-- tokenizer: own byte-level BPE from tokenizer.json, incremental detokenizer, chat template
```

### 3.1 Model and weights

- **Target:** SmolLM2-360M-Instruct (Apache-2.0). **Draft for speculative decoding:** SmolLM2-135M-Instruct, same
  tokenizer. Both are Llama-architecture (GQA, RoPE, RMSNorm, SwiGLU, tied embeddings). Licences and checksums
  recorded in `docs/models.md`.
- **Where weights come from:** a download script with pinned revision and sha256. The build session cannot reach
  Hugging Face (blocked by the environment's network policy), but Kaggle kernels can. So:
  - unit tests and CI use small random configs: `transformers` builds the reference model with random weights,
    saves it as safetensors, and our loader and model must match its logits. No download needed;
  - CPU speed benchmarks in the session use random weights with the real model's shapes (rule 4);
  - real-weight checks (logit match, tokenizer equality on the real vocabulary, quantization quality,
    speculative acceptance, real-text throughput on CPU, and the vLLM comparison on GPU) run in Kaggle kernels.
  If the owner later allows `huggingface.co` in the environment's network settings, the same scripts run in
  the session too. That is optional, not a blocker.
- **Tolerance:** fp32 on CPU, max absolute logit difference at most 1e-3 over 128-token sequences and identical
  argmax at every position; fp16 on GPU, at most 5e-2 and identical greedy output for 64 tokens on the test
  prompts (reported, not hidden, where fp16 diverges).

### 3.2 Tokenizer

Our own byte-level BPE reading `tokenizer.json` (merges, vocabulary, pre-tokenizer regex, special tokens).
Tested for exact equality with the `tokenizers` library on a mixed corpus (code, Unicode, whitespace, emoji).
An incremental detokenizer emits only complete UTF-8 text while streaming, and stop strings are matched across
token boundaries. The chat template is rendered from the model's template with Jinja2.

### 3.3 The steps (each with its benchmark)

| Step | What | Benchmark (against the previous step) |
|---|---|---|
| S1 naive | recompute the whole sequence for every new token | baseline tokens/s and its growth with length |
| S2 KV cache | contiguous per-request K/V tensors | tokens/s vs length, memory per token |
| S3 static batching | pad and run a fixed batch | throughput vs batch size, padding waste |
| S4 continuous batching | scheduler adds and removes requests every step; chunked prefill so long prompts do not stall decodes | throughput and p95 latency on a Poisson trace vs S3 |
| S5 paged KV | fixed-size blocks (16 tokens), block tables, free list; attention gathers blocks; preemption by recompute when memory runs out | max concurrent requests at a fixed memory budget vs S4; cost of the gather |
| S6 prefix caching | blocks keyed by a hash chain of their tokens, ref counts, LRU eviction of free cached blocks | TTFT and throughput on a trace with a shared system prompt; hit rate |
| S7 int8 / int4 | weight-only, per-channel int8 and group-wise (128) int4 packed two per byte; PyTorch int-matmul ops where they exist, else dequantize per layer | memory, tokens/s, and quality loss: perplexity on a fixed WikiText-2 slice and greedy agreement with fp |
| S8 speculative decoding | draft proposes k tokens, target verifies in one pass, rejection sampling keeps the target's distribution exactly | acceptance rate and speedup vs k and temperature |

Notes that matter for honest numbers:

- On CPU, dequantizing weights on the fly can make int4 slower than fp32 even though it uses less memory. If that
  happens, it is reported and explained, not hidden.
- Paged attention written with PyTorch gathers is slower per step than contiguous attention; its gain is memory
  and therefore concurrency. Both effects are measured separately.

### 3.4 Server

- `/v1/completions`, `/v1/chat/completions` (streaming with SSE and non-streaming), `/v1/models`, `/healthz`,
  `/readyz`, `/metrics`.
- **Cancellation:** a client disconnect or an explicit cancel removes the request from the scheduler in the next
  step and frees its KV blocks (tested by checking the free-block count).
- **Queue limits:** a bounded waiting queue and a limit on total waiting tokens; above either, 429 with
  `Retry-After`.
- **Fairness:** requests carry a tenant (from an API key or header). Admission uses deficit round-robin over
  tenants weighted by tokens, so one tenant sending many long prompts cannot starve others. Tested with a
  two-tenant flood.
- **Observability:** JSON logs per request (tenant, tokens in/out, TTFT, total time, finish reason); Prometheus
  histograms for TTFT, inter-token latency and queue time; gauges for running/waiting requests and free KV blocks.
- The engine loop runs in one thread and talks to the asyncio server through thread-safe queues; the server
  never calls the model directly.

## 4. Choices and rejected options

| Decision | Chosen | Rejected and why |
|---|---|---|
| Model family | SmolLM2 360M + 135M | Qwen2.5-0.5B / Qwen3-0.6B: good models, but no smaller sibling with the same tokenizer for speculative decoding; GPT-2: no RoPE, GQA or RMSNorm, so less relevant; TinyLlama 1.1B: over the 1B limit |
| Kernels | PyTorch tensor ops only | Triton or C++ kernels: faster, but against the brief and harder to review; noted as the main reason for the gap to vLLM |
| Reference | `transformers` with the same weights | hand-computed expected values: brittle and not independent |
| KV block size | 16 tokens | smaller: more gather overhead; larger: more waste in the last block; measured once in S5 |
| Preemption | recompute | swap to host memory: CPU is already host memory, so swap adds nothing there |
| Fairness | deficit round-robin by tokens | FIFO: one tenant can starve others; strict priority: needs priorities nobody sets |
| Speculative method | separate draft model | Medusa/EAGLE heads: need training; n-gram/prompt lookup: cheap, may be added as a second variant if time allows |
| Server framework | FastAPI + SSE | gRPC: OpenAI clients expect HTTP+SSE |

## 5. Measurements (all into `results/` with date, hardware, commit, model, dtype and thread count)

- Tokens per second (prefill and decode separately), TTFT, inter-token latency, p95 end-to-end latency under a
  Poisson load at several rates, peak memory (RSS on CPU, `max_memory_allocated` on GPU), KV blocks in use.
- Quality loss from quantization: perplexity delta and greedy agreement vs fp32 (CPU) / fp16 (GPU).
- **CPU comparison:** our engine vs `transformers` generate (same threads, same dtype, same prompts), offline and
  online through the same client.
- **GPU comparison (Kaggle T4):** our engine vs vLLM serving the same model, same trace, same client. Every gap is
  explained in `docs/benchmarks.md` (custom kernels, CUDA graphs, fused sampling, scheduler overhead in Python).

## 6. Risks

| Risk | Effect | What we do |
|---|---|---|
| No Hugging Face access in the session | real weights unavailable here | random-weight tests and benchmarks here; real-weight runs in Kaggle (3.1) |
| Current vLLM releases may not support the T4 (compute 7.5) or Kaggle's CUDA | no GPU comparison | check vLLM's docs at build time; pin a version that supports the T4 and record it; if none works, report the GPU comparison against `transformers` only and say why |
| Python scheduler overhead dominates small models | continuous batching gains look small | measure step overhead separately; explain |
| int4 slower than fp32 on CPU | looks like a failure | report memory and speed separately and explain (3.3) |
| Greedy outputs differ by tiny float differences between batched and unbatched paths | flaky equality tests | compare in fp32 with fixed thread count; where ties are possible, compare logits within tolerance instead of tokens |
| Library APIs change (transformers 5.x, PyTorch) | broken reference tests | pin versions; check official docs at build time |
| Benchmarks noisy on shared CPUs | misleading numbers | warm-up, repeats, medians and p95, fixed threads; never compare numbers across machines |

## 7. Milestones, each with a check

| # | Milestone | Check that proves it |
|---|---|---|
| M0 | Scaffold: package, pyproject with pinned tools, ruff, mypy, pytest, Makefile, benchmark harness skeleton | `make check` passes |
| M1 | Config, safetensors loader, layers, model forward | logits match `transformers` within tolerance on random tiny configs (several shapes, GQA ratios); a Kaggle kernel does the same on the real weights and saves the result |
| M2 | Tokenizer, incremental detokenizer, chat template, sampler | exact equality with `tokenizers` on the test corpus (random tiny vocab here, real vocab in Kaggle); seeded sampling is reproducible; stop strings across token boundaries |
| M3 | S1 naive and S2 KV cache, generation API | greedy tokens identical between S1 and S2; benchmark saved |
| M4 | S3 static and S4 continuous batching with chunked prefill | batched greedy output equals unbatched for every request; Poisson-trace benchmark saved |
| M5 | S5 paged KV with preemption | equality with S4; memory-budget test forces preemption and still gives identical outputs; benchmark saved |
| M6 | S6 prefix caching | equality with cache off; hit rate and TTFT benchmark saved; eviction test |
| M7 | S7 int8 / int4 | perplexity and agreement numbers saved (real weights in Kaggle); memory and speed saved |
| M8 | S8 speculative decoding | greedy output equal to the target alone; a distribution test on a tiny vocabulary shows sampling unchanged; acceptance and speedup saved |
| M9 | Server: OpenAI API, streaming, cancellation, queue limits, fairness, metrics, logs, Dockerfile | e2e tests with the `openai` Python client; disconnect frees blocks; 429 above the limit; two-tenant fairness test |
| M10 | CPU vs `transformers` and Kaggle GPU vs vLLM, docs per technique, README with diagram and a recording of streaming, CI | every README number traceable to a `results/` file; CI green on `claude/ci` in under 10 minutes |

## 8. Interview angles the design must support

Why the KV cache turns quadratic work into linear; what limits batch size (memory, not compute); why paging
helps concurrency but costs per-step time; how prefix hashing works and why it needs ref counts; why weight-only
quantization helps memory-bound decoding on GPU more than on CPU; why rejection sampling keeps the target
distribution exact; where vLLM's speed comes from that this engine does not have.

## 9. Open questions (decided during the build, recorded here)

- vLLM version that runs on the Kaggle T4 (M10): still open. `kaggle/vllm_compare` tries 0.10.2, 0.11.2 and
  0.14.1 in separate virtualenvs and records every attempt; the docs site was not reachable from the build
  session, so the support matrix could not be read in advance.
- Whether PyTorch's int8/int4 matmul ops are usable on the session's CPU (M7): not tried. S7 dequantizes per
  layer, and the benchmark shows what that costs.

## 10. What failed, and what changed from the plan

- **Quantization is slower on CPU.** Predicted in section 3.3 and confirmed: decode is 1.9x (int8) and 4.3x
  (int4) slower than fp32, because every layer is expanded to fp32 on every token (`docs/quantization.md`).
- **Paged admission thrashes.** With no watermark, the S5 benchmark had 52 preemptions for 16 requests. It still
  beat the contiguous engine on throughput, but the recompute work is wasted (`docs/paged-kv.md`).
- **Speculative decoding could not be shown with random weights.** Two unrelated random models never agree, so
  acceptance is 0 and the measured result is the overhead floor only. The real number needs the Kaggle run.
- **A real bug found by the server tests:** the model can sample ids that the tokenizer does not define (padded
  embedding rows), and the detokenizer raised `KeyError`. Unknown ids now decode to nothing (regression test in
  `tests/test_tokenizer.py`).
- **A real inefficiency fixed:** the first KV cache read the whole preallocated buffer every step; it now reads
  only the filled slots (`visible_len`), which changed the S2 numbers (rerun and re-recorded).
- **Perplexity text:** the plan said a WikiText-2 slice. The kernel tries to download it and, if that fails,
  uses this repository's docs and records which one was used (`scripts/get_eval_text.py`).
- **Batch 8 against transformers:** ours is 0.80x offline (`docs/benchmarks.md`); the reasons given there are
  reasoned, not isolated by separate measurements.
- **GPU path:** the engine places tensors on the model's device, but this has never run on a GPU. The first
  Kaggle run is expected to find problems; fixing them is part of the measure stage.
- **Review round 1 found server bugs the unit tests missed:** (1) any exception for one request inside the engine
  thread (an id outside the vocabulary, an out-of-range seed, a request too big for the KV pool) killed the only
  engine thread, and later requests then queued forever; (2) the quadratic BPE merge plus tokenizing on the event loop
  let one long word stall the whole server; (3) a non-streaming client that hung up was not noticed. All three are
  fixed with regression tests (`tests/test_server.py`, `tests/test_tokenizer.py`); the fuzz of the engine core
  (paging, preemption, prefix cache, cancellation) found no mismatch or leak.
