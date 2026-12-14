"""S7 quality: perplexity and greedy agreement of int8 / int4 against fp32, on REAL weights.

Needs a model directory (config.json, *.safetensors) and a tokenizer.json and a text file. Runs on Kaggle
(see kaggle/); the build session cannot download weights. Usage:
    python benchmarks/s7_quant_quality.py --model-dir DIR --text TEXT_FILE [--max-tokens 8192]
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path


from llmengine.bench import BenchResult
from llmengine.evaluation import greedy_agreement, perplexity
from llmengine.loader import load_model
from llmengine.quant import quantize_model, weight_bytes
from llmengine.tokenizer import BPETokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--name", default="s7_quant_quality")
    ap.add_argument("--model-label", default="real-model")
    a = ap.parse_args()
    tok = BPETokenizer.from_file(Path(a.model_dir) / "tokenizer.json")
    ids = tok.encode(Path(a.text).read_text(encoding="utf-8"))[: a.max_tokens]
    fp, _ = load_model(a.model_dir)
    prompts = [ids[i : i + 24] for i in range(0, 24 * 16, 24)]
    rows = []
    for name, bits in (("fp32", None), ("int8", 8), ("int4_g128", 4)):
        m = fp if bits is None else quantize_model(copy.deepcopy(fp), bits)
        row = {
            "variant": name,
            "perplexity": perplexity(m, ids, a.window),
            "greedy_agreement": greedy_agreement(fp, m, prompts, 16),
            "weight_mb": weight_bytes(m) / 1e6,
        }
        rows.append(row)
        print(row)
    params = {
        "tokens": len(ids),
        "window": a.window,
        "agreement_prompts": len(prompts),
        "text": Path(a.text).name,
    }
    print(BenchResult(a.name, a.model_label, "fp32", "real", {"rows": rows}, params).save())


if __name__ == "__main__":
    main()
