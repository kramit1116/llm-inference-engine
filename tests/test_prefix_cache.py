import pytest

from llmengine.batching import ContinuousEngine, Request
from llmengine.generate import generate_cached
from llmengine.kvcache import BlockManager, chain_hash
from llmengine.loader import load_model
from llmengine.sampler import SamplingParams
from refmodel import make_reference


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    make_reference("gqa2", d)
    return load_model(d)[0]


SYSTEM = list(range(1, 41))  # 40 tokens: two full blocks plus a partial one


def engine(model, blocks=24, cache=True, **kw):
    return ContinuousEngine(model, max_batch=4, max_len=96, paged_blocks=blocks, prefix_cache=cache, **kw)


def test_chain_hash_depends_on_whole_prefix():
    a = chain_hash(b"", [1, 2, 3])
    assert a == chain_hash(b"", [1, 2, 3]) and a != chain_hash(b"", [1, 2, 4])
    assert chain_hash(a, [5]) != chain_hash(chain_hash(b"", [9]), [5])


def test_manager_refcounts_lru_and_eviction():
    bm = BlockManager(3, 4)
    a = bm.allocate()
    bm.register(a, b"h1")
    assert bm.lookup(b"h1") == a and bm.ref[a] == 2
    bm.release(a)
    bm.release(a)  # ref 0 -> cached-free, still findable
    assert bm.num_free == 3 and bm.lookup(b"h1") == a
    bm.release(a)
    bm.allocate()
    bm.allocate()  # plain free blocks are used before the cached one is evicted
    assert bm.evictions == 0 and bm.lookup(b"h1") == a
    bm.release(a)
    c = bm.allocate()  # nothing else free: evicts the cached block
    assert c == a and bm.evictions == 1 and bm.lookup(b"h1") is None


def test_second_request_reuses_prefix_and_output_is_unchanged(model):
    eng = engine(model)
    a = Request("a", SYSTEM + [90, 91], 8)
    eng.add(a)
    eng.run_until_done()
    b = Request("b", SYSTEM + [70, 71, 72], 8)
    eng.add(b)
    eng.run_until_done()
    assert a.cached_tokens == 0 and b.cached_tokens == 32  # two full blocks of the shared prefix
    assert b.output == generate_cached(model, b.prompt, 8).token_ids
    assert a.output == generate_cached(model, a.prompt, 8).token_ids
    assert eng.backend.hit_blocks == 2


def test_cache_off_computes_everything(model):
    eng = engine(model, cache=False)
    for i in range(2):
        eng.add(Request(str(i), SYSTEM + [90 + i], 4))
        eng.run_until_done()
    assert eng.backend.hit_blocks == 0


def test_concurrent_requests_share_blocks_while_running(model):
    eng = engine(model, prefill_budget=1000)
    r1 = Request("a", SYSTEM + [90], 12)
    eng.add(r1)
    eng.step()  # r1 prefilled and registered; still running
    r2 = Request("b", SYSTEM + [91], 12)
    eng.add(r2)
    eng.step()
    shared = set(r1.blocks[:2]) & set(r2.blocks[:2])
    assert len(shared) == 2 and all(eng.backend.blocks.ref[b] == 2 for b in shared)
    eng.run_until_done()
    for r in (r1, r2):
        assert r.output == generate_cached(model, r.prompt, 12).token_ids
    assert eng.backend.blocks.num_free == 24  # refcounts all returned to zero


def test_different_prefix_does_not_hit(model):
    eng = engine(model)
    eng.add(Request("a", SYSTEM + [1], 3))
    eng.run_until_done()
    other = [96 - t for t in SYSTEM]
    r = Request("b", other + [1], 3)
    eng.add(r)
    eng.run_until_done()
    assert r.cached_tokens == 0


def test_identical_prompt_still_computes_last_token(model):
    eng = engine(model)
    p = SYSTEM[:32]  # exactly two full blocks
    for i in range(2):
        r = Request(str(i), p, 5)
        eng.add(r)
        eng.run_until_done()
    assert r.cached_tokens == 16  # the final block is recomputed: its logits are needed
    assert r.output == generate_cached(model, p, 5).token_ids


def test_eviction_under_memory_pressure_keeps_outputs_correct(model):
    eng = engine(model, blocks=7, prefill_budget=16)
    reqs = [Request(f"r{i}", SYSTEM[: 20 + i] + [50 + i], 10) for i in range(6)]
    for r in reqs:
        eng.add(r)
    eng.run_until_done()
    for r in reqs:
        assert r.output == generate_cached(model, r.prompt, 10).token_ids, r.id
    assert eng.backend.blocks.num_free == 7


def test_preemption_resume_with_prefix_cache_is_exact(model):
    p = SamplingParams(temperature=1.0, top_k=12, seed=2)
    prompts = [SYSTEM[:30] + [i] for i in range(4)]
    reqs = [Request(f"r{i}", pr, 20, p) for i, pr in enumerate(prompts)]
    eng = engine(model, blocks=7, prefill_budget=16)
    for r in reqs:
        eng.add(r)
    eng.run_until_done()
    assert eng.preemptions > 0
    for r in reqs:
        assert r.output == generate_cached(model, r.prompt, 20, p).token_ids, r.id
