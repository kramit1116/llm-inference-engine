# Benchmarks against transformers and vLLM

Every number below comes from a file in `results/`; the command is given with each table. All CPU numbers are
from one 4-core machine, with PyTorch 2.15 and transformers 5.27, **random weights of the SmolLM2 shapes**
(speed does not depend on weight values; quality is measured separately and needs real weights, see the
pending list at the end). Absolute numbers are not comparable across machines.

## Offline, CPU: ours against `transformers.generate`

`python benchmarks/cpu_offline_vs_transformers.py` -> `results/cpu_offline_vs_transformers.json`. 360M shapes,
fp32, 4 threads, 64-token prompts, 32 new tokens, greedy, median of 3 runs.

| batch | transformers | ours | ours / transformers |
|---|---|---|---|
| 1 | 16.5 tok/s | 17.0 tok/s | 1.03x |
| 8 | 60.9 tok/s | 48.8 tok/s | 0.80x |

At batch 1 the two are the same speed, so the model code is not slower than the reference implementation:
both are limited by the same matrix multiplies. At batch 8 ours is 20% slower. The likely causes (reasoned,
not isolated by a separate measurement): `transformers` prefills all eight prompts in one batched forward pass
while our engine prefills each request on its own (to support chunking), and our decode step pays for
Python scheduling and for building per-step index tensors. Both are costs of generality: the engine can take new
requests mid-flight and `transformers.generate` cannot.

## Online, CPU: our server against a plain transformers server

`python benchmarks/online_compare.py` -> `results/cpu_online_vs_transformers.json`. 135M shapes, 24 requests
(prompts 16-96 token ids, 8-48 new tokens, greedy, `ignore_eos`), the same open-loop Poisson trace sent by the
same client (`benchmarks/online_load.py`, `/v1/completions`) to each server, one server at a time. Ours:
`--max-batch 8 --kv-blocks 512 --prefix-cache`. The baseline (`benchmarks/baseline_server.py`) runs
`model.generate` for one request at a time behind a lock. It is deliberately simple: it is **not** a tuned
serving system, and the comparison shows the value of batching and scheduling, not that this engine beats
mature servers. Latency is from the scheduled send time to the end of the response.

| load | server | tok/s | p50 latency | p95 latency |
|---|---|---|---|---|
| 1 req/s | ours | 25.2 | 3.1 s | 5.3 s |
| 1 req/s | transformers, serial | 15.4 | 8.4 s | 19.8 s |
| 3 req/s | ours | 44.6 | 5.4 s | 7.6 s |
| 3 req/s | transformers, serial | 17.3 | 14.9 s | 29.9 s |

Both servers are overloaded at these rates on 4 cores (the offered load at 1 req/s is about 28 tokens/s), so
the latencies include a growing queue; the throughput column is the fairer one. Ours serves 1.6x to 2.6x the
tokens per second of the serial baseline. A run with streaming enabled (also in the results file) gives the
same throughput. Its time-to-first-token is not reported here: with random weights most sampled ids have no
text, so the first SSE chunk with content arrives only at the end.

## GPU (Tesla T4, Kaggle): ours against transformers; vLLM did not start

`results/gpu_online_ours_vs_transformers_t4.json`, 2026-12-15, SmolLM2-360M-Instruct in fp16, 40 requests per rate on a Poisson
trace through the same client, max batch 8, 512 KV blocks, prefix cache on. This is the first time the engine ran on a GPU; it
worked without changes to the engine (the device placement the server and `ContinuousEngine` already had was enough).

| rate | server | tokens/s | p95 latency | p95 time to first token |
|---|---|---|---|---|
| 2 req/s | ours | 54.2 | 2.6 s | 0.29 s |
| 2 req/s | transformers, one request at a time | 23.2 | 29.6 s | |
| 6 req/s | ours | 107.9 | 4.8 s | 3.0 s |
| 6 req/s | transformers, one request at a time | 23.7 | 40.6 s | |

On the GPU, our server finished 2.3x to 4.6x the tokens per second of the serial baseline, and the baseline queue grows without bound at
both rates. Our throughput here is bound by the offered load, not by the engine: 40 requests at 2 req/s arrive over about
20 s and our wall time was 21.2 s, so 54 tok/s is roughly the rate at which work came in. The engine's peak throughput on the T4
was not measured (a closed-loop or higher-rate run would), and the ratio depends on the chosen rate. The logits on the GPU still match `transformers` (max absolute difference 6.9e-5, `results/real_checks_360m_t4.json`).

**vLLM: no number.** Three versions were tried (`results/vllm_attempts_run2.json`). 0.10.2 started but crashed in its tokenizer
(`all_special_tokens_extended`, a newer `transformers` than it was built for); 0.11.2 and 0.14.1 failed in engine start-up with
the root cause outside the part of the log that was kept. The kernel was changed (pin `transformers<4.57`, force a Triton or
xformers attention backend, `--enforce-eager`, keep 6,000 characters of log) and resubmitted. That rerun
(`llm-engine-vllm-compare`) ended without any output file: two collect jobs returned state `complete` and no files, so no
raw result exists and none is claimed. The measure stage stopped here. Until a vLLM run is in `results/`, this repo makes no claim about how far this engine is from vLLM.

## Still pending

- The vLLM comparison (above): not measured. Three vLLM versions failed to start on the T4 and the last rerun produced no output; it needs a person to look at the Kaggle kernel log. It is not a claim of this repo.
