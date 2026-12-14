"""Build a random Hugging Face Llama model and save it, to use as the reference in tests."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

SHAPES = {
    # name: (hidden, heads, kv_heads, head_dim, layers, intermediate, tie)
    "mha": (32, 4, 4, 8, 2, 64, True),
    "gqa2": (48, 6, 3, 8, 3, 96, True),
    "gqa4_untied": (64, 8, 2, 8, 2, 128, False),
    "wide_head": (32, 2, 1, 32, 2, 64, True),
}


def make_reference(shape: str, directory: Path, seed: int = 0, vocab: int = 97) -> LlamaForCausalLM:
    hidden, heads, kv, hd, layers, inter, tie = SHAPES[shape]
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv,
        head_dim=hd,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=tie,
        attn_implementation="eager",
    )
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():  # random norm weights so the norm is actually tested
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
    model.save_pretrained(directory, safe_serialization=True)
    return model
