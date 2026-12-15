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
            if httpx.get(url + "/v1/models", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise TimeoutError("server did not start")


def with_server(cmd: list[str], port: int, fn, timeout: float = 180):
    import tempfile

    errf = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=errf)
    try:
        url = f"http://127.0.0.1:{port}"
        try:
            wait_ready(url, proc, timeout)
        except (RuntimeError, TimeoutError) as e:
            errf.seek(0)
            raise RuntimeError(f"{e}; server stderr tail:\n{errf.read()[-2000:]}") from e
        return fn(url)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        errf.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smollm2-135m")
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--rates", type=float, nargs="+", default=[1.0, 3.0])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model-dir", help="existing model directory (real weights); default: random weights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--vllm-flags", default="", help="extra flags for the vLLM server, e.g. --enforce-eager")
    ap.add_argument(
        "--vllm-python", help="python of an environment with vllm installed (adds vLLM to the comparison)"
    )
    ap.add_argument("--kv-blocks", type=int, default=512)
    ap.add_argument("--name", default="cpu_online_vs_transformers")
    a = ap.parse_args()
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory() as d:
        model_dir = Path(a.model_dir or d)
        if not a.model_dir:
            build_model_dir(a.preset, model_dir)
        rows = []
        for rate in a.rates:
            trace = make_trace(a.requests, rate, seed=0)
            row: dict = {"rate_req_s": rate}
            ours_cmd = [
                sys.executable, "-m", "llmengine.server", "--model-dir", str(model_dir), "--port", "8101",
                "--threads", str(a.threads), "--max-batch", "8", "--max-len", "256",
                "--device", a.device, "--dtype", a.dtype, "--kv-blocks", str(a.kv_blocks),
                "--prefix-cache", "--max-waiting", "1000",
            ]  # fmt: skip
            base_cmd = [
                sys.executable, str(here / "baseline_server.py"), "--model-dir", str(model_dir),
                "--port", "8102", "--threads", str(a.threads),
                "--device", a.device, "--dtype", a.dtype,
            ]  # fmt: skip

            def drive(url: str, stream: bool = False, trace=trace):
                return asyncio.run(run_trace(url, trace, stream))

            row["ours"] = with_server(ours_cmd, 8101, drive)
            row["ours_streaming"] = with_server(ours_cmd, 8101, lambda u: drive(u, True))
            row["transformers_serial"] = with_server(base_cmd, 8102, drive)
            if a.vllm_python:
                vllm_cmd = [
                    a.vllm_python, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model_dir),
                    "--served-model-name", "m", "--dtype", "half", "--max-model-len", "512",
                    "--gpu-memory-utilization", "0.8", "--port", "8103", *a.vllm_flags.split(),
                ]  # fmt: skip
                row["vllm"] = with_server(vllm_cmd, 8103, drive, timeout=900)
            rows.append(row)
            for k in [k for k in ("ours", "ours_streaming", "transformers_serial", "vllm") if k in row]:
                m = row[k]
                print(rate, k, f"{m['throughput_tok_s']:.1f} tok/s p50 {m['latency_s']['median']:.2f}s "
                      f"p95 {m['latency_s']['p95']:.2f}s")  # fmt: skip
    params = {
        "requests": a.requests,
        "threads": a.threads,
        "ours_flags": "max-batch 8, 512 KV blocks, prefix cache",
    }
    print(
        BenchResult(
            a.name,
            a.preset if not a.model_dir else Path(a.model_dir).name,
            a.dtype,
            "real" if a.model_dir else "random",
            {"rows": rows},
            params,
        ).save()
    )


if __name__ == "__main__":
    main()
