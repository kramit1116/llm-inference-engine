"""S8: speculative decoding speed and acceptance against the target model alone.

Without arguments it uses two UNRELATED random-weight models (a 360M-shape target and a 135M-shape draft).
Their predictions do not agree, so acceptance is near zero: this shows the overhead floor, not a speedup.
With --target-dir and --draft-dir (real weights, e.g. in a Kaggle kernel) it measures real acceptance.
"""

from __future__ import annotations

import argparse
import time

import torch

from llmengine.bench import BenchResult
from llmengine.generate import generate_cached
from llmengine.loader import load_model
from llmengine.presets import PRESETS, random_model
from llmengine.sampler import SamplingParams
from llmengine.speculative import expected_tokens_per_round, generate_speculative


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir")
    ap.add_argument("--draft-dir")
    ap.add_argument("--text", help="text file; prompts are 32-token windows of it (needed with real weights)")
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--name", default="s8_speculative")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.target_dir:
        target, _ = load_model(a.target_dir)
        draft, _ = load_model(a.draft_dir)
        weights, label = "real", "smollm2-360m + smollm2-135m"
    else:
        target, draft = random_model(PRESETS["smollm2-360m"], 0), random_model(PRESETS["smollm2-135m"], 1)
        weights, label = "random", "smollm2-360m + smollm2-135m (shapes; unrelated random weights)"
    vocab = target.cfg.vocab_size
    g = torch.Generator().manual_seed(0)
    if a.text:
        from llmengine.tokenizer import BPETokenizer

        ids = BPETokenizer.from_file(f"{a.target_dir}/tokenizer.json").encode(
            open(a.text, encoding="utf-8").read()
        )
        step = max(1, (len(ids) - 32) // a.n_prompts)
        prompts = [ids[i * step : i * step + 32] for i in range(a.n_prompts)]
    else:
        prompts = [torch.randint(0, vocab, (24,), generator=g).tolist() for _ in range(a.n_prompts)]
    rows = []
    for temp in a.temps:
        sp = SamplingParams(temperature=temp, top_k=0 if temp == 0 else 50, seed=0)
        t0 = time.perf_counter()
        for p in prompts:
            generate_cached(target, p, a.new_tokens, sp)
        base = time.perf_counter() - t0
        for k in a.ks:
            t0 = time.perf_counter()
            acc = prop = rounds = tf = rej = 0
            for p in prompts:
                _, st = generate_speculative(target, draft, p, a.new_tokens, k, sp)
                acc, prop, rounds, tf, rej = (
                    acc + st.accepted,
                    prop + st.proposed,
                    rounds + st.rounds,
                    tf + st.target_forwards,
                    rej + st.rejections,
                )
            dt = time.perf_counter() - t0
            alpha = acc / max(1, prop)  # accepted / proposed (includes never-judged proposals)
            alpha_pos = acc / max(1, acc + rej)  # per-position acceptance, the alpha of Leviathan eq. 1
            row = {
                "temperature": temp, "k": k, "acceptance_rate": alpha, "per_position_acceptance": alpha_pos,
                "tokens_per_round_measured": (acc + rounds) / max(1, rounds),
                "tokens_per_round_formula": expected_tokens_per_round(alpha_pos, k),
                "target_only_s": base, "speculative_s": dt, "speedup": base / dt,
            }  # fmt: skip
            rows.append(row)
            print(row)
    params = {"new_tokens": a.new_tokens, "prompts": len(prompts)}
    print(BenchResult(a.name, label, "fp32", weights, {"rows": rows}, params).save())


if __name__ == "__main__":
    main()
