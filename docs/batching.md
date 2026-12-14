# S3 and S4: static and continuous batching

Decoding one token for one request leaves the CPU or GPU mostly idle: the weights are read once per step,
whatever the batch size. Batching several requests in one step reuses that read. The question is how to form
batches when requests arrive and finish at different times.

**S3 static batching** (`generate_static`): take up to B waiting requests, right-pad the prompts, and decode
in lockstep until the longest request is finished. Costs: shorter prompts are padded (wasted prefill), a
request that stops early keeps occupying a row (wasted decode rows), and a new request waits for the whole
batch to finish.

**S4 continuous batching** (`ContinuousEngine` in `src/llmengine/batching.py`): requests live in cache slots.
Every `step()` does one batched decode over all running requests, then prefills waiting requests in chunks up
to `prefill_budget` tokens. A request that finishes frees its slot at once and the next waiting request takes
it. Chunked prefill matters because a 2,000-token prompt processed in one go would delay every running
decode by that whole forward pass; with chunks the delay per step is bounded by the budget.

## Correctness

`tests/test_batching.py`: every request's output equals running it alone with the S2 path, for several chunk
budgets and batch sizes, for requests that join mid-flight, for stop tokens, and for cancellation (the slot is
freed, other requests are unchanged). Seeded sampling gives the same tokens whatever the other requests in
the batch are, because each request has its own random generator.

## Result

Command: `python benchmarks/s3_s4_batching.py` -> `results/s3_s4_batching.json`. 135M-shape model with
**random weights**, fp32, 4 CPU threads, 24 requests (prompt 16-96 tokens, 8-48 new tokens), the same Poisson
trace replayed for each scheduler, batch size 8, prefill budget 64. One run per rate: noise of 10% or more
between runs is plausible, so the table shows direction, not exact ratios. TTFT for static batching is the
end of the batch's prefill (what a streaming client would see).

| rate | scheduler | tok/s | p50 latency | p95 latency | p50 TTFT | p95 TTFT |
|---|---|---|---|---|---|---|
| 1 req/s | S2 one at a time | 16.7 | 1.46 s | 2.71 s | 0.40 s | 1.32 s |
| 1 req/s | S3 static | 16.8 | 1.11 s | 1.89 s | 0.15 s | 0.67 s |
| 1 req/s | S4 continuous | 16.6 | 0.90 s | 1.59 s | 0.13 s | 0.21 s |
| 4 req/s | S2 one at a time | 28.1 | 6.96 s | 12.49 s | 6.16 s | 11.92 s |
| 4 req/s | S3 static | 53.7 | 3.12 s | 4.48 s | 1.20 s | 2.67 s |
| 4 req/s | S4 continuous | 58.5 | 1.65 s | 2.75 s | 0.18 s | 0.32 s |

Reading it:

- At 1 req/s the machine is not saturated, so throughput equals the arrival rate for all three; only latency
  differs. At 4 req/s the single-request path cannot keep up (its queue grows, p95 12.5 s) and batching about
  doubles throughput.
- S4 beats S3 mostly on latency and TTFT (p95 TTFT 0.32 s against 2.67 s), because a new request starts
  prefill within one step instead of waiting for the running batch. Throughput is similar (58.5 against
  53.7 tok/s). S3 also padded 630 prompt tokens in this run.
- The average decode batch in S4 was 3.3 rows at 4 req/s. The batch is small because the load is moderate
  and this CPU has 4 cores; throughput on CPU grows less with batch size than on a GPU, where decoding is
  limited by memory bandwidth.
- Python scheduler overhead is included in all numbers. It is not measured separately yet.
