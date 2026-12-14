"""S3 static batching and S4 continuous batching with chunked prefill."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from .generate import GenerationOutput
from .kvcache import ContiguousKVCache
from .model import Transformer
from .sampler import GREEDY, SamplingParams, make_generator, sample


@torch.no_grad()
def generate_static(
    model: Transformer,
    prompts: list[list[int]],
    max_new_tokens: int,
    params: SamplingParams = GREEDY,
    stop_ids: frozenset[int] = frozenset(),
) -> tuple[list[GenerationOutput], dict[str, float]]:
    """S3: pad the prompts to one length and decode the whole batch in lockstep until all are done.

    Prompts are right-padded. A padded slot is overwritten by the sequence's own later tokens before any
    query can see it, so no extra mask is needed. Finished sequences keep being computed (that is the
    waste continuous batching removes); the returned stats count it.
    """
    b = len(prompts)
    lens = torch.tensor([len(p) for p in prompts])
    if (lens == 0).any():
        raise ValueError("prompts must not be empty")
    maxlen = int(lens.max())
    cache = ContiguousKVCache(model.cfg, b, maxlen + max_new_tokens, dtype=model.embed_tokens.weight.dtype)
    ids = torch.zeros(b, maxlen, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, : len(p)] = torch.tensor(p)
    positions = torch.arange(maxlen).expand(b, maxlen)
    logits = model(ids, positions, cache)[torch.arange(b), lens - 1]
    gens = [make_generator(params.seed) for _ in range(b)]
    outs: list[list[int]] = [[] for _ in range(b)]
    reasons = ["length"] * b
    done = [False] * b
    pos = lens.clone()
    computed = wasted = 0
    prefill_done_at = time.perf_counter()
    prompt_tokens_computed = b * maxlen
    prompt_tokens_real = int(lens.sum())
    for step in range(max_new_tokens):
        nxt = []
        for i in range(b):
            tok = sample(logits[i], params, gens[i])
            nxt.append(tok)
            if not done[i]:
                outs[i].append(tok)
                if tok in stop_ids:
                    done[i], reasons[i] = True, "stop"
        if all(done) or step == max_new_tokens - 1:
            break
        computed += b
        wasted += sum(done)
        logits = model(torch.tensor(nxt)[:, None], pos[:, None], cache)[:, 0]
        pos = pos + 1
    stats = {
        "decode_rows_computed": float(computed),
        "decode_rows_wasted": float(wasted),
        "prompt_padding_tokens": float(prompt_tokens_computed - prompt_tokens_real),
        "prefill_done_at": prefill_done_at,
    }
    return [GenerationOutput(o, r) for o, r in zip(outs, reasons, strict=True)], stats


# --------------------------------------------------------------------------- continuous batching
@dataclass
class Request:
    id: str
    prompt: list[int]
    max_new_tokens: int
    params: SamplingParams = GREEDY
    stop_ids: frozenset[int] = frozenset()
    on_token: Callable[[int], None] | None = None
    # runtime state
    output: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    slot: int | None = None
    prefilled: int = 0
    arrival: float = 0.0
    first_token_at: float | None = None
    finished_at: float | None = None
    token_times: list[float] = field(default_factory=list)
    generator: torch.Generator | None = None
    next_input: int | None = None  # last sampled token, to be fed in the next decode step

    @property
    def total_len(self) -> int:
        return len(self.prompt) + self.max_new_tokens


class ContinuousEngine:
    """S4: requests join and leave the running batch at every step.

    One ``step()`` does (1) one batched decode over all running requests and (2) prefill chunks for waiting
    requests, up to ``prefill_budget`` tokens in total. Chunking keeps a long prompt from stalling the
    decodes of everyone else for more than one chunk.
    """

    def __init__(
        self,
        model: Transformer,
        max_batch: int = 8,
        max_len: int = 512,
        prefill_budget: int = 64,
    ) -> None:
        self.model = model
        self.max_batch = max_batch
        self.max_len = max_len
        self.prefill_budget = prefill_budget
        self.cache = ContiguousKVCache(model.cfg, max_batch, max_len, dtype=model.embed_tokens.weight.dtype)
        self.free_slots = list(range(max_batch))
        self.waiting: deque[Request] = deque()
        self.prefilling: list[Request] = []
        self.running: list[Request] = []
        self.steps = 0
        self.decode_rows = 0

    def add(self, req: Request) -> None:
        if not req.prompt:
            raise ValueError("prompt must not be empty")
        if req.total_len > self.max_len:
            raise ValueError(f"request needs {req.total_len} tokens, engine max_len is {self.max_len}")
        req.generator = make_generator(req.params.seed)
        req.arrival = time.perf_counter()
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.prefilling or self.running)

    def cancel(self, req: Request) -> None:
        """Remove a request wherever it is and free its slot."""
        for q in (self.waiting, self.prefilling, self.running):
            if req in q:
                q.remove(req)
        self._release(req, "cancelled")

    def _release(self, req: Request, reason: str) -> None:
        req.finish_reason = reason
        req.finished_at = time.perf_counter()
        if req.slot is not None:
            self.free_slots.append(req.slot)
            req.slot = None

    def _emit(self, req: Request, logits_row: torch.Tensor) -> bool:
        """Sample a token for req. Returns True if the request finished."""
        tok = sample(logits_row, req.params, req.generator)
        now = time.perf_counter()
        if req.first_token_at is None:
            req.first_token_at = now
        req.token_times.append(now)
        req.output.append(tok)
        req.next_input = tok
        if req.on_token:
            req.on_token(tok)
        if tok in req.stop_ids:
            self._release(req, "stop")
            return True
        if len(req.output) >= req.max_new_tokens:
            self._release(req, "length")
            return True
        return False

    @torch.no_grad()
    def step(self) -> None:
        self.steps += 1
        # (1) decode all running requests in one batch
        if self.running:
            rows = [r.slot for r in self.running if r.slot is not None]
            ids = torch.tensor([[r.next_input] for r in self.running])
            pos = torch.tensor([[len(r.prompt) + len(r.output) - 1] for r in self.running])
            self.cache.use_rows(rows)
            logits = self.model(ids, pos, self.cache)[:, 0]
            self.decode_rows += len(rows)
            still = []
            for i, r in enumerate(self.running):
                if not self._emit(r, logits[i]):
                    still.append(r)
            self.running = still
        # (2) prefill chunks within the token budget
        budget = self.prefill_budget
        while self.waiting and self.free_slots and len(self.prefilling) + len(self.running) < self.max_batch:
            r = self.waiting.popleft()
            r.slot = self.free_slots.pop(0)
            self.prefilling.append(r)
        for r in list(self.prefilling):
            if budget <= 0:
                break
            n = min(budget, len(r.prompt) - r.prefilled)
            chunk = r.prompt[r.prefilled : r.prefilled + n]
            assert r.slot is not None
            self.cache.use_rows([r.slot])
            pos = torch.arange(r.prefilled, r.prefilled + n)[None]
            logits = self.model(torch.tensor([chunk]), pos, self.cache)
            r.prefilled += n
            budget -= n
            if r.prefilled == len(r.prompt):
                self.prefilling.remove(r)
                if not self._emit(r, logits[0, -1]):
                    self.running.append(r)

    def run_until_done(self) -> None:
        while self.has_work():
            self.step()
