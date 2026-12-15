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

## Real weights: SmolLM2-135M drafting for SmolLM2-360M

Kaggle CPU kernel (rerun, commit 0b5a001), fp32, 4 threads, 6 prompts of 48 new tokens, `results/s8_speculative_real.json`, 2026-12-15:

| temperature | k | accepted / proposed | tokens per round (measured) | speculative vs target alone |
|---|---|---|---|---|
| 0 | 2 | 60% | 2.20 | 0.81x |
| 0 | 4 | 44% | 2.78 | 0.72x |
| 1.0 | 2 | 63% | 2.26 | 0.84x |
| 1.0 | 4 | 49% | 2.98 | 0.76x |

"Tokens per round" is `(accepted + rounds) / rounds`, one target pass per round (the first token comes from the prompt pass
and is not counted). Acceptance is real (44% to 63% of proposals), so each target pass yields 2.2 to 3.0 tokens, yet every
row is **slower** than the target alone. The draft (135M) is more than a third of the target (360M), on a CPU every extra
forward pass costs time, and this engine's per-step overhead is not small; the saving of target passes does not pay for the
draft steps. Speculative decoding helps when the draft is much cheaper than the target or the target pass is memory-bound
on a GPU, which was not tested here.

**What the recorded runs do not contain.** An earlier version of this table had a "formula" column that disagreed with the
measurement, and the gap was put down to clustered acceptance. That was wrong: the column fed `accepted / proposed` into
Leviathan's eq. 1, but that ratio counts proposals after the first rejection of a round, which are never judged. By
construction measured tokens per round is `1 + k * (accepted / proposed)`, so the two could never agree. The column was
removed. The code now counts rejections (`SpecStats.rejections`) and estimates the per-position acceptance as
`accepted / (accepted + rejections)` (`SpecStats.per_position_acceptance`, also written to the results file by
`benchmarks/s8_speculative.py`). `tests/test_speculative.py` checks on a draft with a known acceptance that this estimate
recovers it and that the formula then matches the measured tokens per round. The recorded Kaggle run predates this counter,
so the table above has only measured numbers; a rerun is pending.

For planning, the expected number of tokens per target pass with per-token acceptance `a` is
`(1 - a^(k+1)) / (1 - a)` (`expected_tokens_per_round`); it is printed next to the measured value in every row
of the results file.
