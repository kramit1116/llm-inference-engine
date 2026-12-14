"""Everything needed to serve one model directory: weights, tokenizer, chat template, stop tokens."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..loader import load_model
from ..model import Transformer
from ..tokenizer import BPETokenizer


@dataclass
class Bundle:
    name: str
    model: Transformer
    tokenizer: BPETokenizer
    chat_template: str
    bos_token: str
    eos_token: str
    eos_ids: frozenset[int]


def _token_text(v: object) -> str:
    if isinstance(v, dict):
        return str(v.get("content", ""))
    return "" if v is None else str(v)


class ModelDirError(Exception):
    """The model directory is missing or incomplete; the message says how to get one."""


def check_model_dir(d: Path) -> None:
    missing = [n for n in ("config.json", "tokenizer.json") if not (d / n).exists()]
    if not d.is_dir() or missing or not list(d.glob("*.safetensors")):
        raise ModelDirError(
            f"model directory {d} is empty or incomplete (needs config.json, *.safetensors, tokenizer.json). "
            "Download one: `python scripts/download_weights.py --model smollm2-360m-instruct "
            "--dest weights`; or make a demo model with random weights: "
            "`python scripts/make_tiny_model.py weights/tiny`."
        )


def load_bundle(directory: str | Path, name: str | None = None) -> Bundle:
    d = Path(directory)
    check_model_dir(d)
    model, _ = load_model(d)
    tok = BPETokenizer.from_file(d / "tokenizer.json")
    cfg_path = d / "tokenizer_config.json"
    tcfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    eos = _token_text(tcfg.get("eos_token"))
    ids = {tok.added[eos]} if eos in tok.added else set()
    return Bundle(
        name=name or d.name,
        model=model,
        tokenizer=tok,
        chat_template=tcfg.get("chat_template", ""),
        bos_token=_token_text(tcfg.get("bos_token")),
        eos_token=eos,
        eos_ids=frozenset(ids),
    )
