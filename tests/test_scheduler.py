import threading
import time

import pytest

from llmengine.batching import ContinuousEngine
from llmengine.generate import generate_cached
from llmengine.loader import load_model
from llmengine.sampler import GREEDY
from llmengine.server.scheduler import EngineWorker, FairQueue, Job, Limits, QueueFull
from refmodel import make_reference


def job(i, tenant="a", prompt_len=4, new=4, on_event=lambda k, v: None):
    return Job(i, tenant, list(range(1, prompt_len + 1)), new, GREEDY, frozenset(), on_event)


def test_fair_queue_is_fifo_within_a_tenant():
    q = FairQueue(quantum=100)
    for i in range(3):
        q.push(job(f"j{i}"))
    assert [q.pop().id for _ in range(3)] == ["j0", "j1", "j2"] and q.pop() is None


def test_flooding_tenant_does_not_starve_a_light_one():
    q = FairQueue(quantum=64)
    for i in range(20):
        q.push(job(f"flood{i}", "flood", prompt_len=100, new=100))  # cost 200 each
    for i in range(3):
        q.push(job(f"small{i}", "small", prompt_len=10, new=10))  # cost 20 each
    order = [q.pop().id for _ in range(23)]
    assert max(order.index(f"small{i}") for i in range(3)) <= 4  # all small jobs in the first handful
    assert order.count("flood0") == 1 and len(set(order)) == 23


def test_equal_tenants_share_by_tokens_not_by_requests():
    q = FairQueue(quantum=100)
    for i in range(30):
        q.push(job(f"big{i}", "big", prompt_len=90, new=110))  # cost 200
        q.push(job(f"tiny{i}", "tiny", prompt_len=20, new=30))  # cost 50
    served = {"big": 0, "tiny": 0}
    for _ in range(20):
        j = q.pop()
        served[j.tenant] += j.cost
    assert 0.5 < served["big"] / served["tiny"] < 2.0  # about equal token shares


def test_remove_and_counters():
    q = FairQueue()
    a, b = job("a"), job("b", "t2")
    q.push(a)
    q.push(b)
    assert q.count == 2 and q.waiting_tokens == 16
    assert q.remove(a) and not q.remove(a)
    assert q.count == 1 and q.pop().id == "b" and q.waiting_tokens == 0


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    make_reference("gqa2", d)
    return load_model(d)[0]


def make_worker(model, **kw):
    limits = kw.pop("limits", Limits())
    eng = ContinuousEngine(model, max_batch=kw.pop("max_batch", 2), max_len=64, **kw)
    w = EngineWorker(eng, limits)
    w.start()
    return w


class Collector:
    def __init__(self):
        self.tokens, self.done, self.event = [], None, threading.Event()

    def __call__(self, kind, value):
        if kind == "token":
            self.tokens.append(value)
        else:
            self.done = (kind, value)
            self.event.set()


def test_worker_runs_jobs_and_matches_unbatched(model):
    w = make_worker(model)
    try:
        cols = [Collector() for _ in range(5)]
        prompts = [[1, 2, 3], [9], [5, 6, 7, 8], [3, 3], [40, 41]]
        for i, (p, c) in enumerate(zip(prompts, cols, strict=True)):
            w.submit(Job(f"j{i}", f"t{i % 2}", p, 6, GREEDY, frozenset(), c))
        for c in cols:
            assert c.event.wait(20)
        for p, c in zip(prompts, cols, strict=True):
            assert c.done == ("done", "length") and c.tokens == generate_cached(model, p, 6).token_ids
    finally:
        w.stop()


def test_queue_limits_reject_with_retry_after(model):
    w = EngineWorker(ContinuousEngine(model, 1, 64), Limits(max_waiting=2, max_waiting_tokens=40))
    # not started: nothing drains the queue
    w.submit(job("a", new=6))
    w.submit(job("b", new=6))
    with pytest.raises(QueueFull, match="waiting requests") as e:
        w.submit(job("c", new=6))
    assert e.value.retry_after >= 1
    w2 = EngineWorker(ContinuousEngine(model, 1, 64), Limits(max_waiting=10, max_waiting_tokens=20))
    w2.submit(job("a", new=6))
    with pytest.raises(QueueFull, match="tokens"):
        w2.submit(job("b", prompt_len=10, new=10))


def test_too_long_request_is_a_value_error(model):
    w = EngineWorker(ContinuousEngine(model, 1, 64))
    with pytest.raises(ValueError, match="max_len"):
        w.submit(job("x", prompt_len=60, new=10))


def test_cancel_running_job_frees_its_slot(model):
    w = make_worker(model, max_batch=1)
    try:
        c = Collector()
        w.submit(Job("long", "t", [1, 2, 3], 50, GREEDY, frozenset(), c))
        deadline = time.time() + 10
        while len(c.tokens) < 2 and time.time() < deadline:
            time.sleep(0.01)
        w.cancel("long")
        assert c.event.wait(10) and c.done == ("done", "cancelled")
        time.sleep(0.2)
        assert len(w.engine.free_slots) == 1 and not w.active
        n = len(c.tokens)
        time.sleep(0.2)
        assert len(c.tokens) == n  # no more tokens after cancellation
    finally:
        w.stop()


def test_cancel_queued_job_never_runs(model):
    w = make_worker(model, max_batch=1)
    try:
        first, second = Collector(), Collector()
        w.submit(Job("first", "t", [1, 2, 3], 30, GREEDY, frozenset(), first))
        w.submit(Job("second", "t", [4, 5], 30, GREEDY, frozenset(), second))
        w.cancel("second")
        assert first.event.wait(30)
        time.sleep(0.2)
        assert second.tokens == [] and w.queue.count == 0
    finally:
        w.stop()
