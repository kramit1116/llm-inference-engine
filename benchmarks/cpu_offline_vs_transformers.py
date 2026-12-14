"""Offline CPU comparison: our engine against transformers.generate, same shapes, dtype, threads, prompts.

Both use random weights of the SmolLM2 shape (speed does not depend on weight values). Greedy decoding,
fixed length. batch=1 compares the model code; batch=8 compares transformers' padded static batch with our
continuous engine.
"""

from __future__ import annotations

import argparse
import time

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from llmengine.batching import ContinuousEngine, Request
from llmengine.bench import BenchResult, summarize
from llmengine.generate import generate_cached
from llmengine.presets import PRESETS, random_model


def hf_model_like(cfg) -> LlamaForCausalLM:
    hf = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size,
            num_hidden_layers=cfg.num_layers, num_attention_heads=cfg.num_heads,
            num_key_value_heads=cfg.num_kv_heads, head_dim=cfg.head_dim, rope_theta=cfg.rope_theta,
            max_position_embeddings=cfg.max_position_embeddings, tie_word_embeddings=True,
        )
    ).eval()  # fmt: skip
    return hf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smollm2-360m")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = PRESETS[a.preset]
    ours = random_model(cfg)
    hf = hf_model_like(cfg)
    g = torch.Generator().manual_seed(0)
    rows = []
    for batch in (1, 8):
        prompts = torch.randint(0, cfg.vocab_size, (batch, a.prompt_len), generator=g)
        total = batch * a.new_tokens

        def run_hf(prompts=prompts):
            with torch.no_grad():
                hf.generate(prompts, attention_mask=torch.ones_like(prompts), max_new_tokens=a.new_tokens,
                            min_new_tokens=a.new_tokens, do_sample=False, pad_token_id=0)  # fmt: skip

        def run_ours(prompts=prompts, batch=batch):
            if batch == 1:
                generate_cached(ours, prompts[0].tolist(), a.new_tokens)
                return
            eng = ContinuousEngine(
                ours, max_batch=batch, max_len=a.prompt_len + a.new_tokens, prefill_budget=10_000
            )
            for i in range(batch):
                eng.add(Request(str(i), prompts[i].tolist(), a.new_tokens))
            eng.run_until_done()

        row = {"batch": batch}
        for name, fn in (("transformers", run_hf), ("ours", run_ours)):
            fn()  # warm-up
            times = []
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                fn()
                times.append(time.perf_counter() - t0)
            s = summarize(times)
            row[name] = {"seconds": s, "tok_s_median": total / s["median"]}
        row["ours_over_transformers"] = row["ours"]["tok_s_median"] / row["transformers"]["tok_s_median"]
        rows.append(row)
        print(batch, f"transformers {row['transformers']['tok_s_median']:.1f} tok/s, ours "
              f"{row['ours']['tok_s_median']:.1f} tok/s ({row['ours_over_transformers']:.2f}x)")  # fmt: skip
    params = {"prompt_len": a.prompt_len, "new_tokens": a.new_tokens, "repeats": a.repeats}
    import transformers

    params["transformers_version"] = transformers.__version__
    print(
        BenchResult("cpu_offline_vs_transformers", a.preset, "fp32", "random", {"rows": rows}, params).save()
    )


if __name__ == "__main__":
    main()
