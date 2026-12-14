"""Single-request generation: S1 (recompute everything) and S2 (KV cache)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .kvcache import ContiguousKVCache
from .model import Transformer
from .sampler import GREEDY, SamplingParams, make_generator, sample


@dataclass
class GenerationOutput:
    token_ids: list[int]
    finish_reason: str  # "stop" (hit a stop token) or "length"


def _finish(tok: int, stop_ids: frozenset[int]) -> bool:
    return tok in stop_ids


@torch.no_grad()
def generate_naive(
    model: Transformer,
    prompt: list[int],
    max_new_tokens: int,
    params: SamplingParams = GREEDY,
    stop_ids: frozenset[int] = frozenset(),
) -> GenerationOutput:
    """S1: run the whole sequence through the model for every new token. Quadratic in length."""
    ids = list(prompt)
    gen = make_generator(params.seed)
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(torch.tensor([ids]))[0, -1]
        tok = sample(logits, params, gen)
        out.append(tok)
        ids.append(tok)
        if _finish(tok, stop_ids):
            return GenerationOutput(out, "stop")
    return GenerationOutput(out, "length")


@torch.no_grad()
def generate_cached(
    model: Transformer,
    prompt: list[int],
    max_new_tokens: int,
    params: SamplingParams = GREEDY,
    stop_ids: frozenset[int] = frozenset(),
) -> GenerationOutput:
    """S2: prefill the prompt once, then feed one token per step using the KV cache."""
    if not prompt:
        raise ValueError("prompt must not be empty")
    cache = ContiguousKVCache(
        model.cfg, 1, len(prompt) + max_new_tokens, dtype=model.embed_tokens.weight.dtype
    )
    gen = make_generator(params.seed)
    out: list[int] = []
    positions = torch.arange(len(prompt))[None]
    logits = model(torch.tensor([prompt]), positions, cache)[0, -1]
    pos = len(prompt)
    for _ in range(max_new_tokens):
        tok = sample(logits, params, gen)
        out.append(tok)
        if _finish(tok, stop_ids):
            return GenerationOutput(out, "stop")
        if len(out) == max_new_tokens:
            break
        logits = model(torch.tensor([[tok]]), torch.tensor([[pos]]), cache)[0, -1]
        pos += 1
    return GenerationOutput(out, "length")
