"""Helpers: a tiny model + tokenizer bundle on disk, and a real uvicorn server on a free port."""

from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import uvicorn
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from llmengine.batching import ContinuousEngine
from llmengine.server.app import create_app
from llmengine.server.bundle import load_bundle
from llmengine.server.scheduler import EngineWorker, Limits
from refmodel import make_reference

CHATML = (
    "{% for m in messages %}"
    "{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
CORPUS = [
    "The quick brown fox jumps over the lazy dog. Hello, world! 12345",
    "def add(a, b): return a + b",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
] * 30


def make_bundle_dir(path: Path, vocab_model: int = 400) -> Path:
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(
        vocab_size=vocab_model, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )  # fmt: skip
    tk.train_from_iterator(CORPUS, tr)
    assert tk.get_vocab_size() <= vocab_model
    make_reference("gqa2", path, seed=0, vocab=vocab_model)
    tk.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": CHATML, "eos_token": "<|im_end|>", "bos_token": ""})
    )
    return path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def serve(
    bundle_dir: Path,
    max_batch=4,
    limits: Limits | None = None,
    paged_blocks=None,
    prefix_cache=False,
    step_delay=0.0,
):
    bundle = load_bundle(bundle_dir, "tiny")
    engine = ContinuousEngine(
        bundle.model, max_batch, 128, 32, paged_blocks=paged_blocks, prefix_cache=prefix_cache
    )
    if step_delay:  # make the tiny model slow enough for queues to build up
        real_step = engine.step

        def slow_step():
            time.sleep(step_delay)
            real_step()

        engine.step = slow_step  # type: ignore[method-assign]
    worker = EngineWorker(engine, limits or Limits())
    app = create_app(worker, bundle, default_max_tokens=16)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}", worker, bundle
    finally:
        server.should_exit = True
        t.join(timeout=10)
