# S6: prefix caching

Many requests start with the same tokens: a system prompt, a few-shot block, or the conversation so far. The
keys and values of those tokens are identical for every request, so computing them again is wasted work.

**How it works** (`BlockManager` in `src/llmengine/kvcache.py`, `PagedBackend` in `batching.py`):

- Only *full* blocks are shared. A full block gets a hash that covers its 16 tokens **and the hash of the
  block before it** (`chain_hash`), so two blocks with the same hash have the same entire prefix, not just the
  same 16 tokens (attention at a position depends on everything before it).
- When a request is admitted, its prompt is walked block by block; every block whose hash is in the table is
  taken by reference (`lookup`) and its tokens are skipped in prefill. At least one token is always computed,
  because the logits of the last token are needed to sample the first new token.
- After each prefill chunk, newly completed blocks are registered (`register`; first writer wins).
- Blocks have reference counts. A shared block is never written again: a request's new tokens always go to
  blocks it owns, because sharing stops at a block boundary.
- When a request ends, its blocks are not erased. At reference count 0 a block with a hash becomes
  *cached-free*: kept in LRU order, still findable, and evicted (oldest first) only when the pool has no plain
  free block left. A preempted request that restarts usually finds its own blocks still cached.

## Correctness

`tests/test_prefix_cache.py`: the second request reuses exactly the shared full blocks (32 of 40 shared
tokens, since the third block is only partly shared); outputs equal the uncached single-request path; blocks
are shared with reference count 2 while both run and every count returns to zero afterwards; a different
prefix gets no hit; an identical prompt still recomputes its last block; eviction under memory pressure and
preemption with seeded sampling keep outputs exact; double free and over-release raise.

One caution: KV values computed in a different batch can differ in the last float bits, so in principle a
near-tie could flip a greedy choice between cached and uncached runs. The tests use fp32 and compare exact
tokens; they pass, but the guarantee is "same up to float rounding", not bitwise.

## Results

Command: `python benchmarks/s6_prefix_cache.py` -> `results/s6_prefix_cache.json`. 135M-shape model with
**random weights**, fp32, 4 CPU threads, 24 requests at 3 req/s, a 256-token system prompt (16 blocks) plus
8-32 user tokens and 8-24 new tokens, 256 blocks, batch 8. "Shared" is the fraction of requests that use the
common system prompt (the rest get a different random one). One run per row.

| shared | prefix cache | tok/s | p50 TTFT | p95 TTFT | prompt tokens from cache |
|---|---|---|---|---|---|
| 100% | off | 19.1 | 6.18 s | 9.70 s | 0 / 6606 |
| 100% | on | 40.0 | 0.16 s | 0.49 s | 5760 / 6606 |
| 50% | off | 20.7 | 4.46 s | 9.30 s | 0 / 6679 |
| 50% | on | 33.2 | 1.14 s | 1.88 s | 3200 / 6679 |
| 0% | off | 23.0 | 5.98 s | 8.56 s | 0 / 6581 |
| 0% | on | 22.2 | 6.39 s | 9.23 s | 0 / 6581 |

With every request sharing the prefix, 87% of prompt tokens come from the cache, and TTFT falls from seconds to
a fraction of a second. The load is deliberately heavy: with long prompts the cache-off engine is overloaded,
so its TTFT is mostly queueing delay, which is exactly the delay prefix caching removes. With nothing to share
the cache does not help, and costs little: 22.2 against 23.0 tok/s is within the noise of a single run, and
hashing 16 tokens per block is cheap next to a forward pass. The effect on a real workload depends entirely on
how much prefix its requests share.
