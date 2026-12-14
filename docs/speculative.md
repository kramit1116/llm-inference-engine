# S8: speculative decoding

Decoding is slow because each token needs a full pass over the weights. A pass over `k+1` tokens costs little
more than a pass over one (the weights are read once), so if a cheap *draft* model can guess the next `k`
tokens, the large *target* model can check all of them in one pass and keep the ones it agrees with.

Code: `src/llmengine/speculative.py`.

1. The draft proposes `k` tokens, sampling from its own (temperature, top-k, top-p filtered) distribution `q`.
2. The target runs once over `[last committed token, d1 .. dk]` and gives its distributions `p` at every
   position.
3. `verify` goes left to right: draft token `d` is accepted with probability `min(1, p(d)/q(d))`. At the
   first rejection a token is drawn from the residual `max(0, p - q)` (renormalised) and the round ends. If
   all `k` are accepted, one more token is drawn from `p` at the next position. Each round therefore
   produces between 1 and `k+1` tokens.
4. KV caches: positions beyond the accepted ones hold stale values, but attention only looks at slots
   `<= position` and those slots are overwritten before they are read, so no cache rollback is needed.
   The draft cache is topped up with any committed tokens it has not seen at the start of the next round.

**Why the output distribution is exactly the target's.** For a proposed token `d ~ q`, the probability that the
emitted token is `x` is `min(p(x), q(x))` (accepted) plus the rejection mass times the residual:
`(sum_y max(0, q(y) - p(y))) * max(0, p(x) - q(x)) / (sum_y max(0, p(y) - q(y)))`. The two sums are equal
(both distributions sum to 1), so the second term is `max(0, p(x) - q(x))`, and
`min(p, q) + max(0, p - q) = p`. With greedy decoding `p` and `q` are one-hot, and the rule becomes "accept
while the draft agrees with the target's argmax".

## Tests

`tests/test_speculative.py`:

- `verify` on a 5-token vocabulary with arbitrary `p` and `q`: over 40,000 trials the emitted token's
  frequencies match `p` within 0.012, for three `(p, q)` pairs; the joint distribution of two positions
  matches `p1 x p2`.
- Greedy output equals the target alone for `k` = 1, 3, 5 and for a deliberately poor draft; a draft identical
  to the target is accepted 100% of the time and gives more than 3 tokens per target pass at `k` = 4.
- Stop tokens and length limits are respected; seeded sampling is reproducible; the second-token distribution
  of full speculative sampling matches plain target sampling on a model pair (total variation under 0.1; the noise
  floor at this sample size is about 0.05).

## Results

Command: `python benchmarks/s8_speculative.py` -> `results/s8_speculative.json`. **Random weights, and the
draft and target are unrelated.** So their predictions never agree and acceptance is 0:

| temperature | k | acceptance | tokens per target pass | speculative vs target alone |
|---|---|---|---|---|
| 0 | 2 | 0% | 1.0 | 0.45x |
| 0 | 4 | 0% | 1.0 | 0.28x |
| 1.0 | 2 | 0% | 1.0 | 0.49x |
| 1.0 | 4 | 0% | 1.0 | 0.28x |

This is the worst case, and it measures the overhead: when no proposal is ever accepted, every round pays for
`k` draft steps and a `(k+1)`-token target pass and yields one token, so the engine is 2x to 3.6x slower. It
says nothing about the benefit. **The real speedup depends on how often a real draft model agrees with a real
target model, which needs the real SmolLM2 weights.** The same script runs with `--target-dir` and `--draft-dir`
on Kaggle. Until that run is in `results/`, this repo makes no claim about speculative speedup.

For planning, the expected number of tokens per target pass with per-token acceptance `a` is
`(1 - a^(k+1)) / (1 - a)` (`expected_tokens_per_round`); it is printed next to the measured value in every row
of the results file.
