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

## GPU: ours against vLLM (pending)

Not run yet. It needs a Kaggle T4 kernel with a vLLM version that supports compute capability 7.5 (to be
checked at run time and recorded), the same model, trace and client as above. Expected and to be explained
with measurements when the run exists: vLLM will be much faster, because it has fused attention and sampling
kernels, CUDA graphs and a C++ scheduler, none of which exist in this engine. Until `results/` holds that run,
this repo makes no GPU claim.

## Still pending (need real weights or a GPU)

- Logit match against `transformers` on the real SmolLM2-360M weights, tokenizer equality on the real vocabulary.
- Perplexity and greedy agreement for int8/int4 (`benchmarks/s7_quant_quality.py`).
- Acceptance rate and speedup of speculative decoding with SmolLM2-135M drafting for 360M
  (`benchmarks/s8_speculative.py --target-dir ... --draft-dir ...`).
- The vLLM comparison on a GPU.
