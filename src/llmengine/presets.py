"""Model shapes used for speed benchmarks with random weights (design rule 4).

These follow the public SmolLM2 configs as recorded when the design was written; the Hugging Face hub
is blocked in the build session, so they are re-checked against the real config.json in the Kaggle run.
"""

from __future__ import annotations

import torch

from .config import ModelConfig
from .model import Transformer

SMOLLM2_360M = ModelConfig(
    vocab_size=49152, hidden_size=960, intermediate_size=2560, num_layers=32,
    num_heads=15, num_kv_heads=5, head_dim=64, rms_norm_eps=1e-5, rope_theta=100000.0,
    max_position_embeddings=8192, tie_word_embeddings=True,
)  # fmt: skip
SMOLLM2_135M = ModelConfig(
    vocab_size=49152, hidden_size=576, intermediate_size=1536, num_layers=30,
    num_heads=9, num_kv_heads=3, head_dim=64, rms_norm_eps=1e-5, rope_theta=100000.0,
    max_position_embeddings=8192, tie_word_embeddings=True,
)  # fmt: skip

PRESETS = {"smollm2-360m": SMOLLM2_360M, "smollm2-135m": SMOLLM2_135M}


def random_model(cfg: ModelConfig, seed: int = 0, dtype: torch.dtype = torch.float32) -> Transformer:
    """A model with the right shapes and small random weights. Speed only; outputs are meaningless."""
    torch.manual_seed(seed)
    m = Transformer(cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.02)
    return m.to(dtype).eval()
