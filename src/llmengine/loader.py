"""Load a Llama-family checkpoint from a directory with config.json and *.safetensors."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open

from .config import ModelConfig
from .model import Transformer


def load_state(path: Path) -> dict[str, torch.Tensor]:
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    state: dict[str, torch.Tensor] = {}
    for f in files:
        with safe_open(str(f), framework="pt") as sf:
            for key in sf.keys():  # noqa: SIM118 - safe_open is not a mapping
                state[key] = sf.get_tensor(key)
    return state


def load_model(directory: str | Path, dtype: torch.dtype = torch.float32) -> tuple[Transformer, ModelConfig]:
    path = Path(directory)
    cfg = ModelConfig.from_file(path / "config.json")
    state = load_state(path)
    state = {k.removeprefix("model."): v for k, v in state.items()}
    model = Transformer(cfg)
    if cfg.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    # strict: a missing or unexpected tensor is an error, never silently ignored
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not (cfg.tie_word_embeddings and m == "lm_head.weight")]
    ignorable = [u for u in unexpected if u.endswith("rotary_emb.inv_freq")]
    unexpected = [u for u in unexpected if u not in ignorable]
    if missing or unexpected:
        raise ValueError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    return model.to(dtype).eval(), cfg
