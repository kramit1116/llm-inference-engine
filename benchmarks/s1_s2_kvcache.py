"""S1 vs S2: tokens per second as the prompt grows, naive recompute against the KV cache."""

from __future__ import annotations

import argparse
import time

import torch

from llmengine.bench import BenchResult
from llmengine.generate import generate_cached, generate_naive
from llmengine.presets import PRESETS, random_model


def run(preset: str, lengths: list[int], new_tokens: int, threads: int) -> BenchResult:
    torch.set_num_threads(threads)
    cfg = PRESETS[preset]
    model = random_model(cfg)
    rows = []
    for plen in lengths:
        prompt = torch.randint(0, cfg.vocab_size, (plen,)).tolist()
        row: dict[str, float] = {"prompt_len": plen}
        for name, fn in (("naive", generate_naive), ("kv_cache", generate_cached)):
            fn(model, prompt, 2)  # warm-up
            t0 = time.perf_counter()
            out = fn(model, prompt, new_tokens)
            dt = time.perf_counter() - t0
            row[f"{name}_s"] = dt
            row[f"{name}_tok_s"] = new_tokens / dt
            row[f"{name}_tokens"] = out.token_ids  # type: ignore[assignment]
        row["same_tokens"] = float(row.pop("naive_tokens") == row.pop("kv_cache_tokens"))
        row["speedup"] = row["naive_s"] / row["kv_cache_s"]
        rows.append(row)
        print(row)
    return BenchResult(
        "s1_s2_kvcache", preset, "fp32", "random",
        {"rows": rows}, {"new_tokens": new_tokens, "prompt_lengths": lengths},
    )  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smollm2-360m")
    ap.add_argument("--lengths", type=int, nargs="+", default=[32, 128, 512])
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    print(run(a.preset, a.lengths, a.new_tokens, a.threads).save())
