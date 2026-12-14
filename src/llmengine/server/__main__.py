"""``python -m llmengine.server --model-dir DIR`` starts the server."""

from __future__ import annotations

import argparse
import logging

import torch
import uvicorn

from ..batching import ContinuousEngine
from .app import create_app
from .bundle import ModelDirError, load_bundle
from .scheduler import EngineWorker, Limits


def main() -> None:
    ap = argparse.ArgumentParser(prog="llmengine.server")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = library default)")
    ap.add_argument(
        "--device", default="cpu", help="cpu or cuda (the GPU path is untested until the Kaggle run)"
    )
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--prefill-budget", type=int, default=128)
    ap.add_argument("--kv-blocks", type=int, default=0, help="paged KV blocks of 16 tokens (0 = contiguous)")
    ap.add_argument("--prefix-cache", action="store_true", help="needs --kv-blocks")
    ap.add_argument("--max-waiting", type=int, default=64)
    ap.add_argument("--max-waiting-tokens", type=int, default=32768)
    a = ap.parse_args()
    if a.prefix_cache and not a.kv_blocks:
        ap.error("--prefix-cache needs --kv-blocks")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.threads:
        torch.set_num_threads(a.threads)
    try:
        bundle = load_bundle(a.model_dir)
    except ModelDirError as exc:
        raise SystemExit(f"error: {exc}") from None
    bundle.model.to(device=a.device, dtype=getattr(torch, a.dtype))
    engine = ContinuousEngine(
        bundle.model, a.max_batch, a.max_len, a.prefill_budget,
        paged_blocks=a.kv_blocks or None, prefix_cache=a.prefix_cache,
    )  # fmt: skip
    worker = EngineWorker(engine, Limits(a.max_waiting, a.max_waiting_tokens))
    uvicorn.run(create_app(worker, bundle), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
