"""Kaggle kernel (GPU T4): our server against vLLM and a plain transformers server, same model/trace/client.

vLLM is installed into its own virtualenv, trying several versions in order; every attempt (and the tail of
its error output) is recorded in results/vllm_attempts.json. If none works, the comparison is run without
vLLM and the file says why. The GPU path of our engine has never been run before this kernel: failures here
are expected to teach us something and are recorded, not hidden.
"""

import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

W = "/kaggle/working"
RES = f"{W}/results"
os.makedirs(RES, exist_ok=True)
# Older first: T4 (compute 7.5) support is the question. Each entry: version, extra pins, environment, extra server flags.
# Run 1 showed: 0.10.2 broke on a newer `transformers` than it was built for (all_special_tokens_extended), so it is
# pinned; 0.11.2 and 0.14.1 failed in engine start-up (root cause cut off), so they get --enforce-eager and a Triton
# attention backend (FlashAttention needs compute 8.0), and the log tail is kept much longer.
CANDIDATES = [
    ("0.10.2", "'transformers<4.57'", {"VLLM_ATTENTION_BACKEND": "XFORMERS"}, ""),
    ("0.11.2", "", {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN"}, "--enforce-eager"),
    ("0.14.1", "", {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN"}, "--enforce-eager"),
]
attempts = []


def run(cmd, cwd=None, timeout=3600):
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    print(f"+ {cmd}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}", flush=True)
    return r


bundle = glob.glob("/kaggle/input/**/repo.bundle", recursive=True)[0]
run(f"git clone {bundle} {W}/src")
SRC = f"{W}/src"
py = sys.executable
run(f"{py} -m pip install -q regex && {py} -m pip install -q -e . --no-deps", SRC)
r = run(f"{py} scripts/download_weights.py --model smollm2-360m-instruct --dest {W}/weights --verify docs/checksums", SRC)
MODEL = f"{W}/weights/smollm2-360m-instruct"
if not os.path.exists(f"{MODEL}/model.safetensors"):
    json.dump(
        {"error": "weights download failed", "stderr": r.stderr[-2000:]}, open(f"{RES}/failed.json", "w")
    )
    sys.exit(0)
for f in ("SHA256SUMS", "REVISION"):
    if os.path.exists(f"{MODEL}/{f}"):
        run(f"cp {MODEL}/{f} {RES}/smollm2-360m-instruct.{f.lower()}")

vllm_py = None
vllm_flags = ""
for ver, pins, extra_env, flags in CANDIDATES:
    env = f"{W}/venv_{ver}"
    t0 = time.time()
    # Kaggle's python has no ensurepip, so `-m venv` fails; virtualenv ships its own pip.
    a = run(
        f"{py} -m pip install -q virtualenv && {py} -m virtualenv -q {env} && {env}/bin/pip install -q vllm=={ver} {pins}",
        timeout=2400,
    )
    entry = {"version": ver, "install_exit": a.returncode, "install_stderr_tail": a.stderr[-800:]}
    if a.returncode == 0:
        p = subprocess.Popen(
            f"{env}/bin/python -m vllm.entrypoints.openai.api_server --model {MODEL} --served-model-name m "
            f"--dtype half --max-model-len 512 --gpu-memory-utilization 0.8 --port 8199 {flags}",
            shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **extra_env},
        )  # fmt: skip
        ready = False
        for _ in range(180):
            if p.poll() is not None:
                break
            try:
                urllib.request.urlopen("http://127.0.0.1:8199/v1/models", timeout=2)
                ready = True
                break
            except Exception:
                time.sleep(5)
        p.terminate()
        try:
            out = p.communicate(timeout=30)[0]
        except Exception:
            out = ""
        entry.update(serves=ready, log_tail=out[-6000:])
        if ready:
            vllm_py = f"{env}/bin/python"
            vllm_flags = flags
            os.environ.update(extra_env)  # the comparison server needs the same attention backend
    entry["seconds"] = round(time.time() - t0)
    attempts.append(entry)
    json.dump(attempts, open(f"{RES}/vllm_attempts.json", "w"), indent=2)
    if vllm_py:
        break
    run(f"rm -rf {env}")

cmd = (
    f"{py} benchmarks/online_compare.py --model-dir {MODEL} --device cuda --dtype float16 --kv-blocks 1500 "
    f"--rates 2 6 --requests 40 --name gpu_online_vs_vllm"
)
if vllm_py:
    cmd += f" --vllm-python {vllm_py} --vllm-flags '{vllm_flags}'"
r = run(cmd, SRC, timeout=3000)
json.dump(
    {"exit": r.returncode, "stderr_tail": r.stderr[-3000:], "vllm_used": vllm_py},
    open(f"{RES}/compare_status.json", "w"),
)
run(f"cp {SRC}/results/*.json {RES}/")
run(f"{py} benchmarks/real_weight_checks.py --model-dir {MODEL} --name real_checks_gpu_env --out {RES}", SRC)
