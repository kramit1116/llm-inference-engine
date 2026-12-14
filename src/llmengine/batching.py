"""S3 static batching and S4 continuous batching with chunked prefill."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from .generate import GenerationOutput
from .kvcache import BlockManager, ContiguousKVCache, PagedKVCache, chain_hash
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
    blocks: list[int] = field(default_factory=list)
    preemptions: int = 0
    block_hashes: list[bytes] = field(default_factory=list)
    cached_tokens: int = 0  # prompt tokens served from the prefix cache at the last admission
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


class ContiguousBackend:
    """One preallocated max_len row per request slot (S2/S4 memory model)."""

    def __init__(self, model: Transformer, max_batch: int, max_len: int) -> None:
        w = model.embed_tokens.weight
        self.cache = ContiguousKVCache(model.cfg, max_batch, max_len, dtype=w.dtype, device=w.device)
        self.free_slots = list(range(max_batch))

    def admit(self, req: Request) -> bool:
        if not self.free_slots:
            return False
        req.slot = self.free_slots.pop(0)
        return True

    def ensure(self, req: Request, upto_tokens: int) -> bool:
        return True  # the whole row is already reserved

    def release(self, req: Request) -> None:
        if req.slot is not None:
            self.free_slots.append(req.slot)
            req.slot = None

    def bind(self, reqs: list[Request]) -> ContiguousKVCache:
        self.cache.use_rows([r.slot for r in reqs if r.slot is not None])
        return self.cache

    @property
    def free_units(self) -> int:
        return len(self.free_slots)


class PagedBackend:
    """Blocks of ``block_size`` tokens allocated on demand (S5), optionally shared by prefix (S6)."""

    def __init__(
        self,
        model: Transformer,
        num_blocks: int,
        block_size: int = 16,
        prefix_cache: bool = False,
    ) -> None:
        w = model.embed_tokens.weight
        self.cache = PagedKVCache(model.cfg, num_blocks, block_size, dtype=w.dtype, device=w.device)
        self.blocks = BlockManager(num_blocks, block_size)
        self.prefix_cache = prefix_cache
        self.lookup_blocks = 0
        self.hit_blocks = 0

    def admit(self, req: Request) -> bool:
        if self.prefix_cache and not req.blocks and req.prefilled == 0:
            self._match_prefix(req)
        return True

    def _match_prefix(self, req: Request) -> None:
        """Reuse cached full blocks for the longest matching prefix.

        At least one token is always left to compute, because the logits of the last token are needed.
        """
        bs = self.blocks.block_size
        seq = req.prompt + req.output
        prev = b""
        req.block_hashes = []
        for i in range((len(seq) - 1) // bs):
            h = chain_hash(prev, seq[i * bs : (i + 1) * bs])
            self.lookup_blocks += 1
            b = self.blocks.lookup(h)
            if b is None:
                break
            self.hit_blocks += 1
            req.blocks.append(b)
            req.block_hashes.append(h)
            prev = h
        req.prefilled = len(req.blocks) * bs
        req.cached_tokens = req.prefilled

    def on_prefilled(self, req: Request) -> None:
        """Register the blocks that prefill has just completed so later requests can share them."""
        if not self.prefix_cache:
            return
        bs = self.blocks.block_size
        seq = req.prompt + req.output
        prev = req.block_hashes[-1] if req.block_hashes else b""
        for i in range(len(req.block_hashes), req.prefilled // bs):
            h = chain_hash(prev, seq[i * bs : (i + 1) * bs])
            self.blocks.register(req.blocks[i], h)
            req.block_hashes.append(h)
            prev = h

    def ensure(self, req: Request, upto_tokens: int) -> bool:
        need = self.blocks.blocks_for(upto_tokens) - len(req.blocks)
        if need > self.blocks.num_free:
            return False
        for _ in range(max(0, need)):
            req.blocks.append(self.blocks.allocate())
        return True

    def release(self, req: Request) -> None:
        for b in req.blocks:
            self.blocks.release(b)
        req.blocks = []
        req.block_hashes = []

    def bind(self, reqs: list[Request]) -> PagedKVCache:
        self.cache.bind([r.blocks for r in reqs])
        return self.cache

    @property
    def free_units(self) -> int:
        return self.blocks.num_free


class ContinuousEngine:
    """S4/S5: requests join and leave the running batch at every step.

    One ``step()`` does (1) one batched decode over all running requests and (2) prefill chunks for waiting
    requests, up to ``prefill_budget`` tokens in total. Chunking keeps a long prompt from stalling the
    decodes of everyone else for more than one chunk.

    With a paged backend, memory can run out mid-flight. The newest request is then preempted: its blocks are
    freed, and it goes back to the front of the waiting queue. When it is resumed, the prompt plus the tokens
    it had already produced are prefilled again (recompute), and generation continues exactly where it was.
    """

    def __init__(
        self,
        model: Transformer,
        max_batch: int = 8,
        max_len: int = 512,
        prefill_budget: int = 64,
        paged_blocks: int | None = None,
        block_size: int = 16,
        prefix_cache: bool = False,
    ) -> None:
        self.model = model
        self.device = model.embed_tokens.weight.device
        self.max_batch = max_batch
        self.max_len = max_len
        self.prefill_budget = prefill_budget
        self.paged = paged_blocks is not None
        self.backend: ContiguousBackend | PagedBackend = (
            PagedBackend(model, paged_blocks, block_size, prefix_cache)
            if paged_blocks is not None
            else ContiguousBackend(model, max_batch, max_len)
        )
        self.waiting: deque[Request] = deque()
        self.prefilling: list[Request] = []
        self.running: list[Request] = []
        self.steps = 0
        self.decode_rows = 0
        self.preemptions = 0
        self.peak_running = 0

    @property
    def free_slots(self) -> list[int]:
        assert isinstance(self.backend, ContiguousBackend)
        return self.backend.free_slots

    def check_fits(self, total_tokens: int) -> None:
        """Raise ValueError if a request of this many tokens (prompt + new) can never be served."""
        if total_tokens > self.max_len:
            raise ValueError(f"request needs {total_tokens} tokens, engine max_len is {self.max_len}")
        if isinstance(self.backend, PagedBackend):
            need = self.backend.blocks.blocks_for(total_tokens)
            if need > self.backend.blocks.num_blocks:
                raise ValueError(
                    f"request can never fit in the KV block pool ({need} blocks needed, "
                    f"{self.backend.blocks.num_blocks} exist)"
                )

    def add(self, req: Request) -> None:
        if not req.prompt:
            raise ValueError("prompt must not be empty")
        self.check_fits(req.total_len)
        req.generator = make_generator(req.params.seed)
        req.arrival = time.perf_counter()
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.prefilling or self.running)

    def cancel(self, req: Request) -> None:
        """Remove a request wherever it is and free its memory."""
        for q in (self.waiting, self.prefilling, self.running):
            if req in q:
                q.remove(req)
        self._release(req, "cancelled")

    def _release(self, req: Request, reason: str) -> None:
        req.finish_reason = reason
        req.finished_at = time.perf_counter()
        self.backend.release(req)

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

    def _preempt(self, victim: Request) -> None:
        for q in (self.prefilling, self.running):
            if victim in q:
                q.remove(victim)
        self.backend.release(victim)
        victim.prefilled = 0
        victim.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(victim)

    def _provision_decode(self) -> None:
        """Make sure every running request has a block for the token it is about to write."""
        for r in sorted(self.running, key=lambda x: x.arrival):
            if r not in self.running:
                continue  # preempted while serving an older request
            upto = len(r.prompt) + len(r.output)
            while not self.backend.ensure(r, upto):
                candidates = self.prefilling + self.running
                victim = max(candidates, key=lambda x: x.arrival)
                self._preempt(victim)
                if victim is r:
                    break

    @torch.no_grad()
    def step(self) -> None:
        self.steps += 1
        if self.paged:
            self._provision_decode()
        # (1) decode all running requests in one batch
        if self.running:
            ids = torch.tensor([[r.next_input] for r in self.running], device=self.device)
            pos = torch.tensor(
                [[len(r.prompt) + len(r.output) - 1] for r in self.running], device=self.device
            )
            cache = self.backend.bind(self.running)
            logits = self.model(ids, pos, cache)[:, 0]
            self.decode_rows += len(self.running)
            still = []
            for i, r in enumerate(self.running):
                if not self._emit(r, logits[i]):
                    still.append(r)
            self.running = still
        # (2) prefill chunks within the token budget
        while self.waiting and len(self.prefilling) + len(self.running) < self.max_batch:
            r = self.waiting[0]
            if not self.backend.admit(r):
                break
            self.waiting.popleft()
            self.prefilling.append(r)
        budget = self.prefill_budget
        progressed = False
        for r in list(self.prefilling):
            if budget <= 0:
                break
            seq = r.prompt + r.output  # after a preemption this includes tokens already generated
            n = min(budget, len(seq) - r.prefilled)
            if not self.backend.ensure(r, r.prefilled + n):
                continue  # not enough free blocks yet; wait for running requests to finish
            chunk = seq[r.prefilled : r.prefilled + n]
            cache = self.backend.bind([r])
            pos = torch.arange(r.prefilled, r.prefilled + n, device=self.device)[None]
            logits = self.model(torch.tensor([chunk], device=self.device), pos, cache)
            r.prefilled += n
            budget -= n
            progressed = True
            if isinstance(self.backend, PagedBackend):
                self.backend.on_prefilled(r)
            if r.prefilled == len(seq):
                self.prefilling.remove(r)
                if not self._emit(r, logits[0, -1]):
                    self.running.append(r)
        if not progressed and not self.running and len(self.prefilling) > 1:
            # Several half-prefilled requests hold blocks and none can finish: give blocks back.
            self._preempt(max(self.prefilling, key=lambda x: x.arrival))
        self.peak_running = max(self.peak_running, len(self.running))

    def run_until_done(self) -> None:
        while self.has_work():
            self.step()
