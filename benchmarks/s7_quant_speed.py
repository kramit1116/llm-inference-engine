"""S7 speed and memory: fp32 against int8 and int4 weights (random weights, so no quality numbers here)."""

from __future__ import annotations

import argparse
import copy
import time

import torch

from llmengine.bench import BenchResult, summarize
from llmengine.generate import generate_cached
from llmengine.presets import PRESETS, random_model
from llmengine.quant import quantize_model, weight_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smollm2-360m")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--new-tokens", type=int, default=24)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = PRESETS[a.preset]
    base = random_model(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (64,)).tolist()
    rows = []
    for name, bits in (("fp32", None), ("int8", 8), ("int4_g128", 4)):
        m = base if bits is None else quantize_model(copy.deepcopy(base), bits)
        generate_cached(m, prompt, 4)  # warm-up
        decode, prefill = [], []
        for _ in range(a.repeats):
            t0 = time.perf_counter()
            generate_cached(m, prompt, 1)  # prefill + one token
            t1 = time.perf_counter()
            generate_cached(m, prompt, a.new_tokens)
            t2 = time.perf_counter()
            prefill.append(len(prompt) / (t1 - t0))
            decode.append((a.new_tokens - 1) / ((t2 - t1) - (t1 - t0)))
        row = {
            "variant": name,
            "weight_mb": weight_bytes(m) / 1e6,
            "decode_tok_s": summarize(decode),
            "prefill_tok_s": summarize(prefill),
        }
        rows.append(row)
        print(name, f"{row['weight_mb']:.0f} MB  decode {row['decode_tok_s']['median']:.1f} tok/s  "
              f"prefill {row['prefill_tok_s']['median']:.0f} tok/s")  # fmt: skip
    params = {"new_tokens": a.new_tokens, "prompt_tokens": 64, "repeats": a.repeats}
    print(
        BenchResult("s7_quant_speed", a.preset, "fp32 activations", "random", {"rows": rows}, params).save()
    )


if __name__ == "__main__":
    main()
