"""S5: what paging buys (concurrency at a fixed KV memory budget) and what it costs (gather per step)."""

from __future__ import annotations

import argparse
import random
import time

import torch

from llmengine.batching import ContinuousEngine, Request
from llmengine.bench import BenchResult, summarize
from llmengine.kvcache import ContiguousKVCache, PagedKVCache
from llmengine.presets import PRESETS, random_model


def concurrency(model, cfg, budget_tokens: int, max_len: int, n: int, seed: int) -> dict:
    """Same KV memory (budget_tokens token slots), same requests; contiguous reserves max_len per row."""
    rng = random.Random(seed)
    spec = [
        ([rng.randrange(cfg.vocab_size) for _ in range(rng.randint(24, 40))], rng.randint(24, 40))
        for _ in range(n)
    ]
    out = {}
    for name in ("contiguous", "paged"):
        if name == "contiguous":
            eng = ContinuousEngine(model, max_batch=max(1, budget_tokens // max_len), max_len=max_len)
        else:
            eng = ContinuousEngine(model, max_batch=64, max_len=max_len, paged_blocks=budget_tokens // 16)
        reqs = [Request(str(i), p, k) for i, (p, k) in enumerate(spec)]
        for r in reqs:
            eng.add(r)
        t0 = time.perf_counter()
        eng.run_until_done()
        wall = time.perf_counter() - t0
        out[name] = {
            "wall_s": wall,
            "throughput_tok_s": sum(len(r.output) for r in reqs) / wall,
            "peak_running": eng.peak_running,
            "preemptions": eng.preemptions,
            "kv_bytes": eng.backend.cache.bytes_used(),
            "mean_decode_batch": eng.decode_rows / max(1, eng.steps),
        }
        print(name, out[name])
    return out


def step_cost(model, cfg, batch: int, ctx_lens: list[int], repeats: int = 8) -> list[dict]:
    """Time of one decode step with `batch` sequences already holding `ctx` tokens, per cache type."""
    rows = []
    for ctx in ctx_lens:
        ids = torch.randint(0, cfg.vocab_size, (batch, 1))
        pos = torch.full((batch, 1), ctx)
        res: dict = {"context": ctx, "batch": batch}
        # contiguous
        c = ContiguousKVCache(cfg, batch, ctx + 1)
        # paged, blocks deliberately interleaved between sequences
        nb = -(-(ctx + 1) // 16)
        p = PagedKVCache(cfg, batch * nb, 16)
        tables = [list(range(i, batch * nb, batch)) for i in range(batch)]
        for name, cache in (("contiguous", c), ("paged", p)):
            times = []
            for _ in range(repeats + 2):
                if name == "paged":
                    cache.bind(tables)
                t0 = time.perf_counter()
                with torch.no_grad():
                    model(ids, pos, cache)
                times.append(time.perf_counter() - t0)
            res[f"{name}_ms"] = summarize(times[2:])["median"] * 1000
        res["paged_over_contiguous"] = res["paged_ms"] / res["contiguous_ms"]
        rows.append(res)
        print(res)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smollm2-135m")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = PRESETS[a.preset]
    model = random_model(cfg)
    metrics = {
        "concurrency": concurrency(model, cfg, 512, 256, a.requests, a.seed),
        "step_cost": step_cost(model, cfg, 8, [64, 256, 1024]),
    }
    params = {"budget_tokens": 512, "max_len": 256, "requests": a.requests, "block_size": 16}
    print(BenchResult("s5_paged", a.preset, "fp32", "random", metrics, params).save())


if __name__ == "__main__":
    main()
