"""Speculative decoding (S8): a small draft model proposes k tokens, the target verifies them in one pass.

The accept/reject rule (Leviathan et al., 2023) makes the output distribution exactly the target's:
token d proposed from draft distribution q is accepted with probability min(1, p(d)/q(d)); on rejection a
token is drawn from the residual distribution max(0, p - q), renormalised; if every proposal is accepted one
extra token is drawn from the target's next-position distribution. With greedy decoding p and q are one-hot
and the rule reduces to "accept while the draft agrees with the target's argmax".
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .generate import GenerationOutput
from .kvcache import ContiguousKVCache
from .model import Transformer
from .sampler import GREEDY, SamplingParams, filtered_probs, make_generator


def verify(
    drafts: list[int],
    q_probs: torch.Tensor,
    p_probs: torch.Tensor,
    gen: torch.Generator | None,
) -> tuple[int, int]:
    """Decide how many drafted tokens to keep and which token follows them.

    drafts: k proposed ids; q_probs: (k, V) draft distributions they were drawn from;
    p_probs: (k+1, V) target distributions at the same positions plus one more.
    Returns (n_accepted, next_token).
    """
    k = len(drafts)
    for i, d in enumerate(drafts):
        p, q = p_probs[i, d], q_probs[i, d]
        u = torch.rand(1, generator=gen).item()
        if u * q <= p:  # accept with probability min(1, p/q)
            continue
        residual = (p_probs[i] - q_probs[i]).clamp(min=0)
        total = residual.sum()
        if total <= 0:  # p == q everywhere (cannot happen after a rejection, but stay safe)
            residual = p_probs[i]
            total = residual.sum()
        return i, int(torch.multinomial(residual / total, 1, generator=gen).item())
    return k, int(torch.multinomial(p_probs[k], 1, generator=gen).item())


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    rejections: int = 0  # rounds that ended with a rejected draft token
    target_forwards: int = 0
    draft_forwards: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def per_position_acceptance(self) -> float:
        """Estimate of alpha in Leviathan eq. 1: accepted drafts over drafts that were actually judged.

        Proposals after the first rejection of a round are never judged, so `accepted / proposed`
        underestimates
        alpha; each round judges its accepted drafts plus the one rejected draft (if any).
        """
        judged = self.accepted + self.rejections
        return self.accepted / judged if judged else 0.0

    @property
    def tokens_per_target_forward(self) -> float:
        return (self.accepted + self.rounds) / self.target_forwards if self.target_forwards else 0.0


@torch.no_grad()
def generate_speculative(
    target: Transformer,
    draft: Transformer,
    prompt: list[int],
    max_new_tokens: int,
    k: int = 4,
    params: SamplingParams = GREEDY,
    stop_ids: frozenset[int] = frozenset(),
) -> tuple[GenerationOutput, SpecStats]:
    if not prompt:
        raise ValueError("prompt must not be empty")
    if k < 1:
        raise ValueError("k must be >= 1")
    if target.cfg.vocab_size != draft.cfg.vocab_size:
        raise ValueError("target and draft must share a vocabulary")
    cap = len(prompt) + max_new_tokens + k + 1
    tcache = ContiguousKVCache(target.cfg, 1, cap, dtype=target.embed_tokens.weight.dtype)
    dcache = ContiguousKVCache(draft.cfg, 1, cap, dtype=draft.embed_tokens.weight.dtype)
    gen = make_generator(params.seed)
    stats = SpecStats()

    committed = list(prompt)
    tlogits = target(torch.tensor([committed]), torch.arange(len(committed))[None], tcache)[0, -1]
    stats.target_forwards += 1
    first = int(torch.multinomial(filtered_probs(tlogits, params), 1, generator=gen).item())
    out = [first]
    committed.append(first)
    t_valid = len(prompt)  # positions < t_valid hold correct target K/V
    d_valid = 0  # positions < d_valid hold correct draft K/V
    if first in stop_ids or max_new_tokens == 1:
        return GenerationOutput(out, "stop" if first in stop_ids else "length"), stats

    while True:
        stats.rounds += 1
        # --- draft proposes k tokens (feeding any committed tokens its cache is missing first)
        qs: list[torch.Tensor] = []
        drafts: list[int] = []
        feed = committed[d_valid:]
        pos = torch.arange(d_valid, d_valid + len(feed))[None]
        dl = draft(torch.tensor([feed]), pos, dcache)[0, -1]
        stats.draft_forwards += 1
        d_valid += len(feed)
        for i in range(k):
            q = filtered_probs(dl, params)
            tok = int(torch.multinomial(q, 1, generator=gen).item())
            qs.append(q)
            drafts.append(tok)
            if i < k - 1:
                dl = draft(torch.tensor([[tok]]), torch.tensor([[d_valid]]), dcache)[0, -1]
                stats.draft_forwards += 1
                d_valid += 1
        # --- target verifies [last committed token, d1..dk] in one pass
        feed_t = committed[t_valid:] + drafts
        pos_t = torch.arange(t_valid, t_valid + len(feed_t))[None]
        tl = target(torch.tensor([feed_t]), pos_t, tcache)[0, -k - 1 :]
        stats.target_forwards += 1
        p_probs = filtered_probs(tl, params)
        n, nxt = verify(drafts, torch.stack(qs), p_probs, gen)
        stats.proposed += k
        stats.accepted += n
        stats.rejections += 1 if n < k else 0
        new = drafts[:n] + [nxt]
        # K/V is valid for everything fed before position of the first rejected draft
        t_valid += len(committed[t_valid:]) + n
        d_valid = min(d_valid, t_valid)
        for tok in new:
            out.append(tok)
            committed.append(tok)
            if tok in stop_ids:
                return GenerationOutput(out, "stop"), stats
            if len(out) >= max_new_tokens:
                return GenerationOutput(out, "length"), stats


def expected_tokens_per_round(alpha: float, k: int) -> float:
    """Expected tokens produced per target forward if each proposal is accepted independently with
    probability alpha (Leviathan et al., eq. 1): (1 - alpha^(k+1)) / (1 - alpha)."""
    if alpha >= 1.0:
        return float(k + 1)
    return (1 - alpha ** (k + 1)) / (1 - alpha)
