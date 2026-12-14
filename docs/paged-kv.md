# S5: paged KV memory

A contiguous cache must reserve `max_len` tokens for every request, because nobody knows in advance how long
a reply will be. Most of that memory is empty most of the time, so few requests fit. Paging (the idea behind
vLLM's PagedAttention) cuts the KV memory into blocks of 16 tokens. A request owns a *block table* (a list of
block ids) and gets a new block only when its last one is full. Blocks of one request need not be adjacent.

Code: `BlockManager` and `PagedKVCache` in `src/llmengine/kvcache.py`; `PagedBackend` and the preemption
logic in `src/llmengine/batching.py`. Writing a token needs only (block, offset). Reading gathers the
request's blocks into one contiguous tensor per layer (`buf[block_table]`), then attention runs as before.
This engine has no fused paged-attention kernel, so the gather is a real copy.

**Preemption by recompute.** Blocks can run out while requests are running. The newest request is then
preempted: its blocks are freed and it goes back to the front of the queue. When it is resumed, its prompt
plus the tokens it had already produced are prefilled again, and sampling continues with the same random
generator. Swap-to-host was rejected: on CPU host memory is the same memory.

## Correctness

`tests/test_paged.py` and `tests/test_batching.py`: paged attention over deliberately scattered blocks equals
the dense forward (1e-5); with a pool too small for the load (so preemptions happen) every request still
produces exactly the tokens it produces alone, for greedy and for seeded sampling; after the run all blocks
are free (no leak); a request that can never fit is rejected at admission; cancellation returns blocks.

## Results

Command: `python benchmarks/s5_paged.py` -> `results/s5_paged.json`. 135M-shape model with **random
weights**, fp32, 4 CPU threads, one run.

**Concurrency at a fixed memory budget.** KV budget 512 token slots (23.6 MB). 16 requests arrive at once,
prompts 24-40 tokens and 24-40 new tokens. The contiguous engine reserves `max_len` = 256 per row, so it
fits 2 rows. The paged engine uses 32 blocks.

| engine | peak running | mean decode batch | tok/s | wall | preemptions |
|---|---|---|---|---|---|
| contiguous, 2 rows | 2 | 1.9 | 47.0 | 11.4 s | 0 |
| paged, 32 blocks | 12 | 7.1 | 75.6 | 7.1 s | 52 |

Paging serves much larger batches from the same memory. The 52 preemptions show the weakness of this simple
policy: requests are admitted whenever there is any room, and then many have to be thrown out when they grow.
Each preemption repeats prefill work. A watermark (keep a few blocks free before admitting) would reduce this;
it is not implemented, and no number here claims it.

**Cost of the gather.** One decode step, batch 8, median of 8 runs, blocks interleaved between sequences:

| context tokens | contiguous | paged | paged / contiguous |
|---|---|---|---|
| 64 | 55.9 ms | 60.8 ms | 1.09 |
| 256 | 71.2 ms | 89.5 ms | 1.26 |
| 1024 | 108.5 ms | 157.0 ms | 1.45 |

The extra copy grows with context. So paging costs speed per step and wins memory; whether that is a net win
depends on whether memory is what limits the batch size, which on a real GPU server it usually is.
