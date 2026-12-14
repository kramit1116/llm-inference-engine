"""Quality measurements used for quantization and speculative decoding."""

from __future__ import annotations

import math

import torch

from .model import Transformer


@torch.no_grad()
def perplexity(model: Transformer, ids: list[int], window: int = 256) -> float:
    """exp of the mean next-token negative log-likelihood over non-overlapping windows."""
    nll, count = 0.0, 0
    for start in range(0, len(ids) - 1, window):
        chunk = ids[start : start + window + 1]
        if len(chunk) < 2:
            break
        t = torch.tensor([chunk])
        logits = model(t[:, :-1])[0].to(torch.float32)
        logp = torch.log_softmax(logits, dim=-1)
        nll -= logp.gather(1, t[0, 1:, None]).sum().item()
        count += len(chunk) - 1
    return math.exp(nll / count)


@torch.no_grad()
def greedy_agreement(
    reference: Transformer, other: Transformer, prompts: list[list[int]], steps: int
) -> float:
    """Fraction of positions where ``other`` picks the reference's next token, teacher-forced on the
    reference's own greedy continuation (so one early difference does not hide everything after it)."""
    agree = total = 0
    for p in prompts:
        ids = list(p)
        for _ in range(steps):
            t = torch.tensor([ids])
            want = int(reference(t)[0, -1].argmax())
            got = int(other(t)[0, -1].argmax())
            agree += want == got
            total += 1
            ids.append(want)
    return agree / total
