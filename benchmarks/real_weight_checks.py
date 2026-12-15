"""Correctness checks against transformers for one model directory (real weights in Kaggle, tiny in tests).

1. Logits: max |ours - transformers| and argmax agreement on tokenized texts (design tolerance 1e-3, fp32).
2. Tokenizer: exact equality with the `tokenizers` library on a mixed corpus.
3. Chat template: equality with transformers' apply_chat_template.
4. Greedy generation: our KV-cache path against transformers.generate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from llmengine.bench import BenchResult
from llmengine.chat import render_chat
from llmengine.generate import generate_cached
from llmengine.loader import load_model
from llmengine.tokenizer import BPETokenizer

TEXTS = [
    "The quick brown fox jumps over the lazy dog. 12345 + 67890 = 80235",
    "def add(a, b):\n    return a + b  # adds numbers\n",
    "Hello, world! It's a test: don't panic, we're fine; they'll see.",
    "Unicode: café, naïve, 東京, привет, emoji 😀🚀, tabs\tand   spaces",
    "    indented\n\n\nblank lines\r\nwindows line ending",
    "Serving a language model well is mostly about memory, scheduling and doing less work.",
    "",
    " ",
    "x" * 200,
    "mixed 日本語 and العربية text, 1234567890123",
]
CHATS = [
    [{"role": "user", "content": "hi"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
    [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c\nwith newline"},
    ],
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--max-seq", type=int, default=128)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--name", default="real_weight_checks")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = Path(a.model_dir)
    ours, _ = load_model(d)
    hf = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()
    tok = BPETokenizer.from_file(d / "tokenizer.json")
    ref_tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    hf_tok = AutoTokenizer.from_pretrained(d)

    # 1. logits
    worst, agree, total = 0.0, 0, 0
    for text in TEXTS:
        ids = tok.encode(text)[: a.max_seq]
        if not ids:
            continue
        t = torch.tensor([ids])
        with torch.no_grad():
            got, want = ours(t), hf(t).logits
        worst = max(worst, (got - want).abs().max().item())
        agree += int((got.argmax(-1) == want.argmax(-1)).sum())
        total += len(ids)
    # 2. tokenizer
    tok_mismatch = [t for t in TEXTS if tok.encode(t) != ref_tok.encode(t).ids]
    # 3. chat template
    template = (d / "tokenizer_config.json").exists() and hf_tok.chat_template
    chat_mismatch = []
    if template:
        cfg_tokens = {"bos_token": hf_tok.bos_token or "", "eos_token": hf_tok.eos_token or ""}
        for conv in CHATS:
            want = hf_tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            if render_chat(hf_tok.chat_template, conv, True, **cfg_tokens) != want:
                chat_mismatch.append(conv)
    # 4. greedy generation
    gen_equal, gen_total = 0, 0
    divergences: list[dict] = []  # where a prompt differs and how close the reference's top two choices were
    for text in TEXTS[:5]:
        ids = tok.encode(text)[:48]
        if not ids:
            continue
        eos = hf.generation_config.eos_token_id
        stops = frozenset([eos] if isinstance(eos, int) else (eos or []))
        with torch.no_grad():
            # Both sides stop at the end-of-sequence token. (An earlier version forced `min_new_tokens` on the
            # reference, which forbids that token, so a prompt whose greedy decoding wants to stop differed.)
            want_ids = hf.generate(
                torch.tensor([ids]), max_new_tokens=a.new_tokens, do_sample=False, pad_token_id=0,
            )[0, len(ids):].tolist()  # fmt: skip
        for i, t in enumerate(want_ids):
            if t in stops:
                want_ids = want_ids[: i + 1]
                break
        gen_total += 1
        got_ids = generate_cached(ours, ids, a.new_tokens, stop_ids=stops).token_ids
        gen_equal += got_ids == want_ids
        if got_ids != want_ids:
            j = next(
                (i for i, (x, y) in enumerate(zip(got_ids, want_ids, strict=False)) if x != y),
                min(len(got_ids), len(want_ids)),
            )
            with torch.no_grad():
                row = hf(torch.tensor([ids + want_ids[:j]])).logits[0, -1].float()
                ours_row = ours(torch.tensor([ids + want_ids[:j]]))[0, -1].float()
            top = row.topk(2)
            divergences.append({
                "prompt": TEXTS.index(text), "first_difference_at": j,
                "reference_top2_margin": round((top.values[0] - top.values[1]).item(), 6),
                "reference_token": want_ids[j], "our_token": got_ids[j],
                "our_token_is_reference_second": got_ids[j] == top.indices[1].item(),
                "max_abs_logit_diff_here": round((ours_row - row).abs().max().item(), 6),
            })  # fmt: skip
    metrics = {
        "logits": {
            "max_abs_diff": worst, "tolerance": a.tolerance, "passed": worst <= a.tolerance,
            "argmax_agreement": agree / total, "positions": total,
        },
        "tokenizer": {"texts": len(TEXTS), "mismatches": len(tok_mismatch), "passed": not tok_mismatch},
        "chat_template": {
            "checked": bool(template), "mismatches": len(chat_mismatch), "passed": not chat_mismatch,
        },
        "greedy_generation": {
            "prompts": gen_total, "identical": gen_equal,
            "new_tokens": a.new_tokens, "divergences": divergences,
        },
    }  # fmt: skip
    print(metrics)
    BenchResult(a.name, a.label or d.name, "fp32", "real", metrics).save(a.out)


if __name__ == "__main__":
    main()
