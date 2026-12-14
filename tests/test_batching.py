import pytest

from llmengine.batching import ContinuousEngine, Request, generate_static
from llmengine.generate import generate_cached
from llmengine.loader import load_model
from llmengine.sampler import SamplingParams
from refmodel import make_reference


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    make_reference("gqa2", d)
    return load_model(d)[0]


PROMPTS = [[1, 2, 3], [9], [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17], [3, 3], [40, 41, 42, 43, 44]]


def test_static_equals_unbatched(model):
    outs, stats = generate_static(model, PROMPTS, 9)
    for p, o in zip(PROMPTS, outs, strict=True):
        assert o.token_ids == generate_cached(model, p, 9).token_ids
    assert stats["prompt_padding_tokens"] == 5 * 13 - sum(map(len, PROMPTS))


def test_static_counts_wasted_rows_when_one_stops_early(model):
    solo = generate_cached(model, PROMPTS[0], 8).token_ids
    stop = frozenset({solo[1]})
    outs, stats = generate_static(model, PROMPTS[:2], 8, stop_ids=stop)
    assert outs[0].finish_reason == "stop" and outs[0].token_ids == solo[: solo.index(solo[1]) + 1]
    assert stats["decode_rows_wasted"] > 0


@pytest.mark.parametrize("budget", [4, 16, 1000])
@pytest.mark.parametrize("max_batch", [2, 8])
def test_continuous_equals_unbatched(model, budget, max_batch):
    eng = ContinuousEngine(model, max_batch=max_batch, max_len=64, prefill_budget=budget)
    reqs = [Request(f"r{i}", p, 7 + i) for i, p in enumerate(PROMPTS)]
    for r in reqs:
        eng.add(r)
    eng.run_until_done()
    for r in reqs:
        assert r.output == generate_cached(model, r.prompt, r.max_new_tokens).token_ids
        assert r.finish_reason == "length"
    assert sorted(eng.free_slots) == list(range(max_batch))


def test_requests_joining_mid_flight(model):
    eng = ContinuousEngine(model, max_batch=3, max_len=64, prefill_budget=8)
    first = Request("a", PROMPTS[2], 12)
    eng.add(first)
    for _ in range(4):
        eng.step()
    late = [Request("b", PROMPTS[0], 6), Request("c", PROMPTS[3], 6)]
    for r in late:
        eng.add(r)
    eng.run_until_done()
    for r in [first, *late]:
        assert r.output == generate_cached(model, r.prompt, r.max_new_tokens).token_ids


def test_seeded_sampling_independent_of_batch_mates(model):
    p = SamplingParams(temperature=1.0, top_k=10, seed=5)
    solo = Request("s", PROMPTS[0], 8, p)
    e1 = ContinuousEngine(model, 4, 64)
    e1.add(solo)
    e1.run_until_done()
    e2 = ContinuousEngine(model, 4, 64)
    mixed = Request("m", PROMPTS[0], 8, p)
    for r in (Request("x", PROMPTS[2], 8), mixed, Request("y", PROMPTS[1], 8)):
        e2.add(r)
    e2.run_until_done()
    assert mixed.output == solo.output


def test_cancel_frees_slot_and_others_unaffected(model):
    eng = ContinuousEngine(model, max_batch=2, max_len=64)
    a, b = Request("a", PROMPTS[0], 20), Request("b", PROMPTS[1], 6)
    eng.add(a)
    eng.add(b)
    for _ in range(3):
        eng.step()
    eng.cancel(a)
    assert a.finish_reason == "cancelled" and len(eng.free_slots) == 1
    eng.run_until_done()
    assert b.output == generate_cached(model, b.prompt, 6).token_ids
    assert len(eng.free_slots) == 2


def test_stop_token_and_queueing_beyond_batch(model):
    solo = generate_cached(model, PROMPTS[0], 6).token_ids
    eng = ContinuousEngine(model, max_batch=1, max_len=64)
    a = Request("a", PROMPTS[0], 6, stop_ids=frozenset({solo[2]}))
    b = Request("b", PROMPTS[1], 4)
    eng.add(a)
    eng.add(b)
    eng.run_until_done()
    assert a.finish_reason == "stop" and a.output == solo[: solo.index(solo[2]) + 1]
    assert b.output == generate_cached(model, PROMPTS[1], 4).token_ids


def test_too_long_request_rejected(model):
    eng = ContinuousEngine(model, max_batch=1, max_len=10)
    with pytest.raises(ValueError, match="max_len"):
        eng.add(Request("a", list(range(8)), 5))


def test_chunked_prefill_does_not_block_decode(model):
    eng = ContinuousEngine(model, max_batch=2, max_len=128, prefill_budget=4)
    short = Request("s", [1, 2], 10)
    eng.add(short)
    eng.step()
    eng.step()
    n_before = len(short.output)
    eng.add(Request("long", list(range(1, 41)), 3))
    for _ in range(5):
        eng.step()
    assert len(short.output) >= n_before + 5  # one token per step while the long prompt is chunked in


def _paged_run(model, reqs, blocks, **kw):
    eng = ContinuousEngine(model, max_batch=kw.pop("max_batch", 8), max_len=96, paged_blocks=blocks, **kw)
    for r in reqs:
        eng.add(r)
    eng.run_until_done()
    return eng


def test_paged_equals_unbatched_with_plenty_of_memory(model):
    reqs = [Request(f"r{i}", p, 9) for i, p in enumerate(PROMPTS)]
    eng = _paged_run(model, reqs, 64)
    for r in reqs:
        assert r.output == generate_cached(model, r.prompt, 9).token_ids
    assert eng.preemptions == 0 and eng.backend.blocks.num_free == 64


@pytest.mark.parametrize("blocks", [5, 6, 8])
def test_preemption_by_recompute_keeps_outputs_identical(model, blocks):
    prompts = [list(range(1, 30)), list(range(30, 52)), list(range(60, 70)), [7, 8, 9]]
    reqs = [Request(f"r{i}", p, 24) for i, p in enumerate(prompts)]
    eng = _paged_run(model, reqs, blocks, prefill_budget=16)
    assert eng.preemptions > 0, "the pool was meant to be too small"
    for r in reqs:
        assert r.output == generate_cached(model, r.prompt, 24).token_ids, r.id
        assert r.finish_reason == "length"
    assert eng.backend.blocks.num_free == blocks  # no block leaked


def test_preempted_seeded_sampling_still_matches(model):
    p = SamplingParams(temperature=1.0, top_k=15, seed=11)
    prompts = [list(range(1, 30)), list(range(30, 52)), list(range(60, 70))]
    reqs = [Request(f"r{i}", pr, 20, p) for i, pr in enumerate(prompts)]
    eng = _paged_run(model, reqs, 6, prefill_budget=16)
    assert eng.preemptions > 0
    for r in reqs:
        assert r.output == generate_cached(model, r.prompt, 20, p).token_ids


def test_request_larger_than_pool_is_rejected(model):
    eng = ContinuousEngine(model, max_batch=2, max_len=96, paged_blocks=2)
    with pytest.raises(ValueError, match="never fit"):
        eng.add(Request("big", list(range(40)), 10))


def test_paged_cancel_returns_blocks(model):
    eng = ContinuousEngine(model, max_batch=4, max_len=96, paged_blocks=16)
    a = Request("a", list(range(20)), 30)
    eng.add(a)
    for _ in range(4):
        eng.step()
    assert eng.backend.blocks.num_free < 16
    eng.cancel(a)
    assert eng.backend.blocks.num_free == 16


def test_paged_fits_more_concurrent_requests_than_contiguous_at_equal_memory(model):
    # Memory budget: 8 blocks x 16 tokens = 128 token slots. Contiguous rows reserve max_len=64 each.
    reqs = lambda: [Request(f"r{i}", [1 + i, 2, 3, 4], 6) for i in range(8)]  # noqa: E731
    contiguous = ContinuousEngine(model, max_batch=128 // 64, max_len=64)
    paged = ContinuousEngine(model, max_batch=8, max_len=64, paged_blocks=8)
    for e in (contiguous, paged):
        for r in reqs():
            e.add(r)
        e.run_until_done()
    assert contiguous.peak_running <= 2 and paged.peak_running >= 6
