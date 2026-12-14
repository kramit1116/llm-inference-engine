"""Admission control, per-tenant fairness and the engine worker thread.

The HTTP layer never touches the model. It submits ``Job`` objects; one worker thread owns the engine, runs
``step()`` in a loop and reports events back through thread-safe callbacks.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from ..batching import ContinuousEngine, Request
from ..sampler import SamplingParams


class WorkerDead(Exception):
    """The engine thread has stopped after an unexpected error; nothing more can be served."""


class QueueFull(Exception):
    def __init__(self, reason: str, retry_after: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


@dataclass
class Job:
    id: str
    tenant: str
    prompt: list[int]
    max_new_tokens: int
    params: SamplingParams
    stop_ids: frozenset[int]
    on_event: Callable[[str, object], None]  # called from the worker thread; must be thread-safe
    submitted_at: float = field(default_factory=time.perf_counter)
    engine_admitted_at: float | None = None
    request: Request | None = None
    cancelled: bool = False

    @property
    def cost(self) -> int:
        return len(self.prompt) + self.max_new_tokens


class FairQueue:
    """Deficit round-robin over tenants, weighted by token cost.

    Each tenant has its own FIFO. A tenant may be served when its deficit covers the cost of its oldest job;
    otherwise it gets another ``quantum`` of credit and the turn passes on. A tenant that sends many long
    prompts therefore cannot delay a tenant that sends a few short ones by more than about one round.
    """

    def __init__(self, quantum: int = 256) -> None:
        self.quantum = quantum
        self.queues: dict[str, deque[Job]] = {}
        self.deficit: dict[str, int] = {}
        self.active: deque[str] = deque()
        self.waiting_tokens = 0
        self.count = 0

    def push(self, job: Job) -> None:
        if job.tenant not in self.queues:
            self.queues[job.tenant] = deque()
            self.deficit[job.tenant] = 0
            self.active.append(job.tenant)
        self.queues[job.tenant].append(job)
        self.waiting_tokens += job.cost
        self.count += 1

    def pop(self) -> Job | None:
        while self.active:
            t = self.active[0]
            q = self.queues[t]
            if self.deficit[t] >= q[0].cost:
                job = q.popleft()
                self.deficit[t] -= job.cost
                self.waiting_tokens -= job.cost
                self.count -= 1
                if not q:
                    self._drop(t)
                return job
            self.deficit[t] += self.quantum
            self.active.rotate(-1)
        return None

    def remove(self, job: Job) -> bool:
        q = self.queues.get(job.tenant)
        if q is None or job not in q:
            return False
        q.remove(job)
        self.waiting_tokens -= job.cost
        self.count -= 1
        if not q:
            self._drop(job.tenant)
        return True

    def _drop(self, tenant: str) -> None:
        del self.queues[tenant]
        del self.deficit[tenant]
        self.active.remove(tenant)


@dataclass
class Limits:
    max_waiting: int = 64
    max_waiting_tokens: int = 32768
    quantum: int = 256


class EngineWorker:
    def __init__(self, engine: ContinuousEngine, limits: Limits | None = None) -> None:
        self.engine = engine
        self.limits = limits or Limits()
        self.queue = FairQueue(self.limits.quantum)
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop_flag = False
        self.thread: threading.Thread | None = None
        self.active: dict[str, Job] = {}
        self.cancel_ids: set[str] = set()
        self.on_finished: Callable[[Job], None] | None = None
        self.error: BaseException | None = None

    # ------------------------------------------------------------- called from the HTTP thread
    def submit(self, job: Job) -> None:
        with self.lock:
            if self.error is not None:  # fail fast: nobody is going to run this request
                raise WorkerDead(f"the engine stopped: {self.error!r}")
            self.engine.check_fits(job.cost)  # ValueError: too long for max_len or for the KV block pool
            if self.queue.count >= self.limits.max_waiting:
                raise QueueFull("too many waiting requests", self._retry_after())
            if self.queue.waiting_tokens + job.cost > self.limits.max_waiting_tokens:
                raise QueueFull("too many waiting tokens", self._retry_after())
            self.queue.push(job)
        self.wake.set()

    def cancel(self, job_id: str) -> None:
        with self.lock:
            self.cancel_ids.add(job_id)
        self.wake.set()

    def _retry_after(self) -> int:
        return max(1, -(-self.queue.count // max(1, self.engine.max_batch)))

    def stats(self) -> dict[str, int]:
        with self.lock:
            waiting = self.queue.count
        e = self.engine
        free_blocks = e.backend.free_units if e.paged else -1
        return {
            "waiting": waiting,
            "running": len(e.running) + len(e.prefilling),
            "free_blocks": free_blocks,
            "preemptions": e.preemptions,
        }

    # ------------------------------------------------------------------ the worker thread
    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_flag = True
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=10)

    def _in_engine(self) -> int:
        e = self.engine
        return len(e.waiting) + len(e.prefilling) + len(e.running)

    def _apply_cancels(self) -> None:
        with self.lock:
            ids, self.cancel_ids = self.cancel_ids, set()
            queued = []
            for i in ids:
                job = self.active.get(i)
                if job is None:
                    queued.append(i)
        for i in ids:
            job = self.active.get(i)
            if job and job.request:
                job.cancelled = True
                self.engine.cancel(job.request)
                self._finish(job)
        # jobs that are still in the fair queue: find and drop them
        if queued:
            with self.lock:
                for t in list(self.queue.queues):
                    for j in list(self.queue.queues.get(t, [])):
                        if j.id in queued:
                            j.cancelled = True
                            self.queue.remove(j)

    def _admit(self) -> None:
        while self._in_engine() < self.engine.max_batch:
            with self.lock:
                job = self.queue.pop()
            if job is None:
                return

            def on_token(tok: int, j: Job = job) -> None:
                j.on_event("token", tok)

            try:  # a request the engine refuses fails alone; it must not take the engine thread down
                req = Request(
                    job.id, job.prompt, job.max_new_tokens, job.params, job.stop_ids, on_token=on_token
                )
                self.engine.add(req)
            except Exception as exc:
                job.on_event("rejected", f"{type(exc).__name__}: {exc}")
                continue
            job.request = req
            job.engine_admitted_at = time.perf_counter()
            self.active[job.id] = job
            req.arrival = job.submitted_at  # latency is counted from submission, not from engine admission

    def _finish(self, job: Job) -> None:
        self.active.pop(job.id, None)
        assert job.request is not None
        job.on_event("done", job.request.finish_reason)
        if self.on_finished:
            self.on_finished(job)

    def _run(self) -> None:
        try:
            while not self.stop_flag:
                self._apply_cancels()
                self._admit()
                if self.engine.has_work():
                    self.engine.step()
                    for job in list(self.active.values()):
                        if job.request and job.request.finish_reason is not None:
                            self._finish(job)
                else:
                    self.wake.wait(timeout=0.05)
                    self.wake.clear()
        except BaseException as exc:  # make the failure visible instead of silently stopping
            with self.lock:
                self.error = exc  # from now on submit() refuses new work
                waiting = []
                while (queued := self.queue.pop()) is not None:
                    waiting.append(queued)
            for job in [
                *self.active.values(),
                *waiting,
            ]:  # nobody may be left waiting for an engine that is gone
                job.on_event("error", repr(exc))
            raise
