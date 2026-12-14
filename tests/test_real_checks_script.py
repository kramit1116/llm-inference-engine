"""The Kaggle check script is itself tested here, against a tiny random model directory."""

import json
import subprocess
import sys
from pathlib import Path

from serverfix import make_bundle_dir


def test_real_weight_check_script_passes_on_tiny_model(tmp_path):
    d = make_bundle_dir(tmp_path / "m")
    root = Path(__file__).parent.parent
    out = tmp_path / "out"
    r = subprocess.run(
        [sys.executable, str(root / "benchmarks/real_weight_checks.py"), "--model-dir", str(d)]
        + ["--out", str(out)],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-2000:]
    m = json.loads((out / "real_weight_checks.json").read_text())["metrics"]
    assert m["logits"]["passed"] and m["logits"]["argmax_agreement"] == 1.0
    assert m["tokenizer"]["passed"] and m["chat_template"]["passed"] and m["chat_template"]["checked"]
    assert m["greedy_generation"]["identical"] == m["greedy_generation"]["prompts"] > 0
