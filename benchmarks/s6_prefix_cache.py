"""S6: prefix caching on a trace where every request starts with the same system prompt."""

from __future__ import annotations

import argparse
import random

import torch

from llmengine.batching import ContinuousEngine
from llmengine.bench import BenchResult
from llmengine.presets import PRESETS, random_model
from s3_s4_batching import TraceItem, run_continuous


def shared_prefix_trace(n, rate, vocab, seed, system_len, shared_fraction=1.0):
    rng = random.Random(seed)
    system = [rng.randrange(vocab) for _ in range(system_len)]
    t, items = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        user = [rng.randrange(vocab) for _ in range(rng.randint(8, 32))]
        prefix = (
            system if rng.random() < shared_fraction else [rng.randrange(vocab) for _ in range(system_len)]
        )
        items.append(TraceItem(t, prefix + user, rng.randint(8, 24)))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smollm2-135m")
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--rate", type=float, default=3.0)
    ap.add_argument("--system-len", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = PRESETS[a.preset]
    model = random_model(cfg)
    rows = []
    for frac in (1.0, 0.5, 0.0):
        trace = shared_prefix_trace(a.requests, a.rate, cfg.vocab_size, a.seed, a.system_len, frac)
        row = {"shared_fraction": frac}
        for name, cache in (("cache_off", False), ("cache_on", True)):
            eng = ContinuousEngine(
                model, max_batch=8, max_len=512, prefill_budget=64, paged_blocks=256, prefix_cache=cache
            )
            m = run_continuous(model, trace, 8, 64, engine=eng)
            m["block_hit_rate"] = eng.backend.hit_blocks / max(1, eng.backend.lookup_blocks)
            m["evictions"] = eng.backend.blocks.evictions
            row[name] = m
            tp, tt = m["throughput_tok_s"], m["ttft_s"]
            hit = f"{m['prompt_tokens_from_cache']}/{m['prompt_tokens_total']}"
            print(
                frac, name, f"{tp:.1f} tok/s ttft p50 {tt['median']:.2f}s p95 {tt['p95']:.2f}s cached {hit}"
            )
        rows.append(row)
    params = {"requests": a.requests, "rate": a.rate, "system_len": a.system_len, "blocks": 256}
    print(BenchResult("s6_prefix_cache", a.preset, "fp32", "random", {"rows": rows}, params).save())


if __name__ == "__main__":
    main()
