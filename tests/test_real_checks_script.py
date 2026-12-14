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


def test_quality_and_speculative_scripts_run_on_a_tiny_model(tmp_path):
    d = make_bundle_dir(tmp_path / "m")
    text = tmp_path / "text.txt"
    text.write_text("The quick brown fox jumps over the lazy dog. Hello, world! 12345 " * 40)
    root = Path(__file__).parent.parent
    out = tmp_path / "res"

    def run(*args):
        r = subprocess.run(
            [sys.executable, *args], capture_output=True, text=True, timeout=600, cwd=out.parent
        )
        assert r.returncode == 0, r.stderr[-2000:]

    run(str(root / "benchmarks/s7_quant_quality.py"), "--model-dir", str(d), "--text", str(text),
        "--max-tokens", "600", "--window", "64", "--name", "q")  # fmt: skip
    q = json.loads((tmp_path / "results/q.json").read_text())["metrics"]["rows"]
    assert [r["variant"] for r in q] == ["fp32", "int8", "int4_g128"]
    assert q[0]["greedy_agreement"] == 1.0 and q[1]["perplexity"] < 2 * q[0]["perplexity"]
    run(str(root / "benchmarks/s8_speculative.py"), "--target-dir", str(d), "--draft-dir", str(d),
        "--text", str(text), "--new-tokens", "10", "--ks", "2", "--temps", "0", "--n-prompts", "2",
        "--name", "s")  # fmt: skip
    rows = json.loads((tmp_path / "results/s.json").read_text())["metrics"]["rows"]
    assert rows[0]["acceptance_rate"] == 1.0  # the draft is the target itself
