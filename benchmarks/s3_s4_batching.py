"""S2 (one request at a time) vs S3 (static batches) vs S4 (continuous batching) on a Poisson trace.

The same request trace (arrival times, prompt and output lengths) is replayed against each scheduler.
Latency is measured from a request's arrival to its last token; TTFT to its first token. For static
batching, all requests of a batch finish when the batch finishes.
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass

import torch

from llmengine.batching import ContinuousEngine, Request, generate_static
from llmengine.bench import BenchResult, summarize
from llmengine.presets import PRESETS, random_model


@dataclass
class TraceItem:
    arrival: float
    prompt: list[int]
    new_tokens: int


def make_trace(n: int, rate: float, vocab: int, seed: int, prompt_range=(16, 96), out_range=(8, 48)):
    rng = random.Random(seed)
    t, items = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        plen = rng.randint(*prompt_range)
        items.append(TraceItem(t, [rng.randrange(vocab) for _ in range(plen)], rng.randint(*out_range)))
    return items


def metrics(lat: list[float], ttft: list[float], tokens: int, wall: float) -> dict:
    return {
        "throughput_tok_s": tokens / wall,
        "wall_s": wall,
        "latency_s": summarize(lat),
        "ttft_s": summarize(ttft),
    }


def run_continuous(model, trace, max_batch: int, budget: int, engine: ContinuousEngine | None = None):
    eng = engine or ContinuousEngine(model, max_batch=max_batch, max_len=256, prefill_budget=budget)
    start = time.perf_counter()
    reqs: list[tuple[TraceItem, Request]] = []
    pending = list(trace)
    while pending or eng.has_work():
        now = time.perf_counter() - start
        while pending and pending[0].arrival <= now:
            it = pending.pop(0)
            r = Request(str(len(reqs)), it.prompt, it.new_tokens)
            eng.add(r)
            r.arrival = start + it.arrival  # latency counts from the scheduled arrival
            reqs.append((it, r))
        if eng.has_work():
            eng.step()
        elif pending:
            time.sleep(max(0.0, pending[0].arrival - (time.perf_counter() - start)))
    wall = time.perf_counter() - start
    lat = [r.finished_at - r.arrival for _, r in reqs]
    ttft = [r.first_token_at - r.arrival for _, r in reqs]
    out = metrics(lat, ttft, sum(len(r.output) for _, r in reqs), wall)
    out["decode_rows_per_step"] = eng.decode_rows / max(1, eng.steps)
    out["preemptions"] = eng.preemptions
    out["prompt_tokens_from_cache"] = sum(r.cached_tokens for _, r in reqs)
    out["prompt_tokens_total"] = sum(len(r.prompt) for _, r in reqs)
    return out


def run_static(model, trace, batch: int, new_tokens_cap: int | None = None):
    start = time.perf_counter()
    pending = list(trace)
    lat, ttft, tokens, wasted, padding = [], [], 0, 0.0, 0.0
    while pending:
        now = time.perf_counter() - start
        if pending[0].arrival > now:
            time.sleep(pending[0].arrival - now)
            now = time.perf_counter() - start
        group = [it for it in pending if it.arrival <= now][:batch]
        pending = pending[len(group) :]
        # static batching decodes for as many steps as the longest request needs
        _outs, st = generate_static(model, [g.prompt for g in group], max(g.new_tokens for g in group))
        end = time.perf_counter() - start
        first = st["prefill_done_at"] - start
        for g in group:
            lat.append(end - g.arrival)
            ttft.append(first - g.arrival)
            tokens += g.new_tokens  # tokens the client asked for; extra decoded tokens are waste
        wasted += st["decode_rows_wasted"]
        padding += st["prompt_padding_tokens"]
    wall = time.perf_counter() - start
    out = metrics(lat, ttft, tokens, wall)
    out["prompt_padding_tokens"] = padding
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smollm2-135m")
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--rates", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = PRESETS[a.preset]
    model = random_model(cfg)
    rows = []
    for rate in a.rates:
        trace = make_trace(a.requests, rate, cfg.vocab_size, a.seed)
        row = {"rate_req_s": rate}
        row["s2_sequential"] = run_continuous(model, trace, 1, 1000)
        row["s3_static"] = run_static(model, trace, a.batch)
        row["s4_continuous"] = run_continuous(model, trace, a.batch, a.budget)
        rows.append(row)
        for k in ("s2_sequential", "s3_static", "s4_continuous"):
            m = row[k]
            print(f"rate={rate} {k}: {m['throughput_tok_s']:.1f} tok/s  p95 latency "
                  f"{m['latency_s']['p95']:.1f}s  p95 ttft {m['ttft_s']['p95']:.1f}s")  # fmt: skip
    params = {"requests": a.requests, "batch": a.batch, "prefill_budget": a.budget, "seed": a.seed}
    res = BenchResult("s3_s4_batching", a.preset, "fp32", "random", {"rows": rows}, params)
    print(res.save())


if __name__ == "__main__":
    main()
