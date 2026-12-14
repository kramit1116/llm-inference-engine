# S1 and S2: the KV cache

**S1 (naive)** runs the whole sequence through the model for every new token. Work per token grows with the
length of the sequence, so generating n tokens costs O(n^2) attention and O(n) full forward passes.
**S2** runs the prompt once (prefill), stores each layer's keys and values, and then feeds only the newest
token. Work per token is one token's worth of matrix multiplies plus attention over the cached keys.

Code: `src/llmengine/kvcache.py` (cache), `src/llmengine/generate.py` (`generate_naive`, `generate_cached`),
`src/llmengine/model.py` (attention reads and writes the cache). The cache is one preallocated tensor per
layer, written with `scatter_` at the token's absolute position; the attention mask `slot <= position` hides
slots that are not filled yet.

Correctness (tests/test_generate.py): greedy and seeded-sampling outputs are identical between S1 and S2, and
greedy output equals `transformers.generate` on the same random weights.

## Result

Command: `python benchmarks/s1_s2_kvcache.py` -> `results/s1_s2_kvcache.json`. SmolLM2-360M shapes with
**random weights** (speed only), fp32, 4 CPU threads, 32 new tokens, one run per cell after a warm-up (no
repeats yet, so treat differences under ~10% as noise).

| prompt tokens | S1 tok/s | S2 tok/s | S2 / S1 |
|---|---|---|---|
| 32 | 5.6 | 15.9 | 2.8x |
| 128 | 2.5 | 13.5 | 5.4x |
| 512 | 0.66 | 9.8 | 15.0x |

S1 gets slower with length because every token recomputes the whole prompt. S2 also slows down with length
(15.9 to 9.8 tok/s), because each step still reads the whole cache for every layer: attention work per token
is linear in the context. The cache only reads the filled slots (`visible_len`), not the whole buffer.
Paged KV (S5) changes how that memory is held, not how much of it is read.
