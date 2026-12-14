"""Online CPU comparison: our server against a plain transformers server, same client and same trace."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM

from llmengine.bench import BenchResult
from llmengine.presets import PRESETS
from online_load import make_trace, run_trace


def build_model_dir(preset: str, path: Path) -> None:
    c = PRESETS[preset]
    torch.manual_seed(0)
    hf = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=c.vocab_size, hidden_size=c.hidden_size, intermediate_size=c.intermediate_size,
            num_hidden_layers=c.num_layers, num_attention_heads=c.num_heads,
            num_key_value_heads=c.num_kv_heads,
            head_dim=c.head_dim, rope_theta=c.rope_theta, tie_word_embeddings=True,
        )
    )  # fmt: skip
    with torch.no_grad():
        for p in hf.parameters():
            p.normal_(0, 0.02)
    hf.save_pretrained(path, safe_serialization=True)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())  # fmt: skip
    tk.train_from_iterator(["hello world " * 50], tr)
    tk.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text('{"eos_token": "<|endoftext|>"}')


def wait_ready(url: str, proc: subprocess.Popen, timeout: float = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited early")
        try:
            if httpx.get(url + "/healthz", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise TimeoutError("server did not start")


def with_server(cmd: list[str], port: int, fn):
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}"
        wait_ready(url, proc)
        return fn(url)
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smollm2-135m")
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--rates", type=float, nargs="+", default=[1.0, 3.0])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory() as d:
        model_dir = Path(d)
        build_model_dir(a.preset, model_dir)
        rows = []
        for rate in a.rates:
            trace = make_trace(a.requests, rate, seed=0)
            row: dict = {"rate_req_s": rate}
            ours_cmd = [
                sys.executable, "-m", "llmengine.server", "--model-dir", str(model_dir), "--port", "8101",
                "--threads", str(a.threads), "--max-batch", "8", "--max-len", "256",
                "--kv-blocks", "512", "--prefix-cache", "--max-waiting", "1000",
            ]  # fmt: skip
            base_cmd = [
                sys.executable, str(here / "baseline_server.py"), "--model-dir", str(model_dir),
                "--port", "8102", "--threads", str(a.threads),
            ]  # fmt: skip

            def drive(url: str, stream: bool = False, trace=trace):
                return asyncio.run(run_trace(url, trace, stream))

            row["ours"] = with_server(ours_cmd, 8101, drive)
            row["ours_streaming"] = with_server(ours_cmd, 8101, lambda u: drive(u, True))
            row["transformers_serial"] = with_server(base_cmd, 8102, drive)
            rows.append(row)
            for k in ("ours", "ours_streaming", "transformers_serial"):
                m = row[k]
                print(rate, k, f"{m['throughput_tok_s']:.1f} tok/s p50 {m['latency_s']['median']:.2f}s "
                      f"p95 {m['latency_s']['p95']:.2f}s")  # fmt: skip
    params = {
        "requests": a.requests,
        "threads": a.threads,
        "ours_flags": "max-batch 8, 512 KV blocks, prefix cache",
    }
    print(
        BenchResult("cpu_online_vs_transformers", a.preset, "fp32", "random", {"rows": rows}, params).save()
    )


if __name__ == "__main__":
    main()
