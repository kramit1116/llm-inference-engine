"""Finding 4 of review 1: an empty model directory gives a clear message; the demo model needs no extras."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from llmengine.server.bundle import ModelDirError, load_bundle

ROOT = Path(__file__).parent.parent


def test_empty_model_dir_gives_a_clear_error(tmp_path):
    with pytest.raises(ModelDirError, match="download_weights.py"):
        load_bundle(tmp_path)
    with pytest.raises(ModelDirError, match="make_tiny_model.py"):
        load_bundle(tmp_path / "does-not-exist")


def test_server_exits_with_the_message_not_a_stack_trace(tmp_path):
    r = subprocess.run([sys.executable, "-m", "llmengine.server", "--model-dir", str(tmp_path)],
                       capture_output=True, text=True, timeout=60)  # fmt: skip
    assert r.returncode != 0 and "make_tiny_model.py" in r.stderr and "Traceback" not in r.stderr


def test_tiny_model_script_output_loads_in_both_engines(tmp_path):
    out = tmp_path / "tiny"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_tiny_model.py"), str(out)],
                       capture_output=True, text=True, timeout=300)  # fmt: skip
    assert r.returncode == 0, r.stderr[-1500:]
    bundle = load_bundle(out)
    ids = torch.tensor([bundle.tokenizer.encode("Hello, world")])
    from transformers import LlamaForCausalLM

    hf = LlamaForCausalLM.from_pretrained(out, dtype=torch.float32).eval()  # a real HF checkpoint
    with torch.no_grad():
        assert (bundle.model(ids) - hf(ids).logits).abs().max() < 1e-3
