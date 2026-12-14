"""A deliberately plain transformers-based server for comparison: one request at a time, no batching,
no streaming, no KV sharing. It speaks the same /v1/completions subset as our server."""

from __future__ import annotations

import argparse
import threading

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import LlamaForCausalLM


class Req(BaseModel):
    model: str | None = None
    prompt: list[int]
    max_tokens: int = 16
    temperature: float = 0.0
    ignore_eos: bool = True
    stream: bool = False


def make_app(model_dir: str, device: str = "cpu", dtype: str = "float32") -> FastAPI:
    model = LlamaForCausalLM.from_pretrained(model_dir, dtype=getattr(torch, dtype)).to(device).eval()
    lock = threading.Lock()
    app = FastAPI()

    @app.get("/v1/models")
    def models() -> dict:
        return {"data": [{"id": "m"}]}

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/completions")
    def completions(r: Req) -> dict:
        ids = torch.tensor([r.prompt], device=device)
        with lock, torch.no_grad():  # sync endpoint runs in a worker thread; the lock serialises requests
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=r.max_tokens,
                                 min_new_tokens=r.max_tokens, do_sample=False, pad_token_id=0)  # fmt: skip
        n = out.shape[1] - ids.shape[1]
        return {"choices": [{"index": 0, "text": "", "finish_reason": "length"}],
                "usage": {"prompt_tokens": ids.shape[1], "completion_tokens": n}}  # fmt: skip

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    uvicorn.run(make_app(a.model_dir, a.device, a.dtype), host="127.0.0.1", port=a.port, log_level="warning")
