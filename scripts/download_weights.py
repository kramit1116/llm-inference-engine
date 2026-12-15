"""Download a model from Hugging Face by plain HTTPS, with a pinned revision and sha256 recording.

    python scripts/download_weights.py --model smollm2-360m-instruct --dest weights
    python scripts/download_weights.py --model smollm2-360m-instruct --dest weights --verify docs/checksums

Without --verify it writes `SHA256SUMS` next to the files. With --verify DIR it compares against
DIR/<model>.sha256 and fails on any difference. Both models are Apache-2.0 (see docs/models.md).
The pin is the sha256 of every file (docs/checksums/, recorded by the Kaggle run on 2026-12-15 and identical
across two runs): `main` may move, but a download that differs from the recorded digests fails with --verify.
REVISION also records the commit the host reports, when it sends one.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.error
import urllib.request
from pathlib import Path

MODELS = {
    "smollm2-360m-instruct": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "smollm2-135m-instruct": "HuggingFaceTB/SmolLM2-135M-Instruct",
}
FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
]
# Not pinned by name (the first runs recorded only "main"); the checksums in docs/checksums are the pin.
REVISIONS: dict[str, str] = {}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(model: str, dest: Path, revision: str | None = None) -> Path:
    repo = MODELS[model]
    rev = revision or REVISIONS.get(model, "main")
    out = dest / model
    out.mkdir(parents=True, exist_ok=True)
    commit = ""
    for name in FILES:
        target = out / name
        if target.exists():
            continue
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
        try:
            with urllib.request.urlopen(url) as resp, target.open("wb") as fh:  # noqa: S310 - fixed https host
                commit = commit or resp.headers.get("X-Repo-Commit", "")  # the commit that "main" resolved to
                shutil.copyfileobj(resp, fh)
        except urllib.error.HTTPError as exc:
            if name == "generation_config.json" and exc.code == 404:
                continue  # optional
            raise
    lines = [f"{sha256_of(out / n)}  {n}" for n in FILES if (out / n).exists()]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    (out / "REVISION").write_text(f"{repo}@{rev}\n" + (f"commit {commit}\n" if commit else ""))
    return out


def verify(model_dir: Path, expected_file: Path) -> list[str]:
    want = dict(line.split("  ", 1)[::-1] for line in expected_file.read_text().split("\n") if line.strip())
    bad = []
    for name, digest in want.items():
        got = sha256_of(model_dir / name) if (model_dir / name).exists() else "missing"
        if got != digest:
            bad.append(f"{name}: expected {digest}, got {got}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, choices=sorted(MODELS))
    ap.add_argument("--dest", default="weights")
    ap.add_argument("--revision")
    ap.add_argument("--verify", metavar="CHECKSUM_DIR")
    a = ap.parse_args()
    for m in a.model:
        out = download(m, Path(a.dest), a.revision)
        print(f"{m}: downloaded to {out}")
        if a.verify:
            bad = verify(out, Path(a.verify) / f"{m}.sha256")
            if bad:
                raise SystemExit("checksum mismatch:\n" + "\n".join(bad))
            print(f"{m}: checksums match")


if __name__ == "__main__":
    main()
