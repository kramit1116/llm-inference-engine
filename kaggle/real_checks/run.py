"""Kaggle kernel: real-weight checks for llm-inference-engine (CPU, internet on).

Runs every step even if an earlier one fails, and records the exit code of each in results/steps.json.
Outputs end up in /kaggle/working/results (each file under 3 MB).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time

W = "/kaggle/working"
RES = f"{W}/results"
os.makedirs(RES, exist_ok=True)
steps = {}


def sh(name, cmd, cwd=None):
    t0 = time.time()
    print(f"=== {name}: {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True)
    steps[name] = {"exit": r.returncode, "seconds": round(time.time() - t0, 1)}
    json.dump(steps, open(f"{RES}/steps.json", "w"), indent=2)
    return r.returncode == 0


bundle = glob.glob("/kaggle/input/**/repo.bundle", recursive=True)[0]
sh("clone", f"git clone {bundle} {W}/src")
SRC = f"{W}/src"
sh(
    "install",
    f"{sys.executable} -m pip install -q regex && {sys.executable} -m pip install -q -e . --no-deps",
    SRC,
)
py = sys.executable
ok = sh(
    "download",
    f"{py} scripts/download_weights.py --model smollm2-360m-instruct --model smollm2-135m-instruct "
    f"--dest {W}/weights --verify docs/checksums",
    SRC,
)
for m in ("smollm2-360m-instruct", "smollm2-135m-instruct"):
    shutil.copy(f"{W}/weights/{m}/SHA256SUMS", f"{RES}/{m}.sha256") if os.path.exists(
        f"{W}/weights/{m}/SHA256SUMS"
    ) else None
    shutil.copy(f"{W}/weights/{m}/REVISION", f"{RES}/{m}.revision") if os.path.exists(
        f"{W}/weights/{m}/REVISION"
    ) else None
sh("eval_text", f"{py} scripts/get_eval_text.py --out {W}/eval_text.txt", SRC)
if os.path.exists(f"{W}/eval_text.txt.source"):
    shutil.copy(f"{W}/eval_text.txt.source", f"{RES}/eval_text_source.txt")
T, D = f"{W}/weights/smollm2-360m-instruct", f"{W}/weights/smollm2-135m-instruct"
if ok:
    for label, d in (("360m", T), ("135m", D)):
        sh(
            f"checks_{label}",
            f"{py} benchmarks/real_weight_checks.py --model-dir {d} --name real_checks_{label} --out {RES}",
            SRC,
        )
    sh(
        "quant_quality",
        f"{py} benchmarks/s7_quant_quality.py --model-dir {T} --text {W}/eval_text.txt --max-tokens 4096 --window 512 --name s7_quant_quality_real --model-label smollm2-360m-instruct",
        SRC,
    )
    sh(
        "speculative",
        f"{py} benchmarks/s8_speculative.py --target-dir {T} --draft-dir {D} --text {W}/eval_text.txt --new-tokens 48 --ks 2 4 --temps 0 1.0 --n-prompts 6 --name s8_speculative_real",
        SRC,
    )
    sh("cpu_vs_hf_real_shapes", f"{py} benchmarks/cpu_offline_vs_transformers.py --preset smollm2-360m", SRC)
# The checkout carries the results committed earlier; copy only what this run wrote there (newer than the clone),
# so a committed file can never replace the file of this run.
started = os.path.getmtime(f"{SRC}/pyproject.toml")
for f in glob.glob(f"{SRC}/results/*.json"):
    if os.path.getmtime(f) > started + 1 and not os.path.exists(f"{RES}/{os.path.basename(f)}"):
        shutil.copy(f, RES)
