import pytest
import torch

from llmengine.generate import generate_cached, generate_naive
from llmengine.kvcache import ContiguousKVCache
from llmengine.loader import load_model
from llmengine.sampler import SamplingParams
from refmodel import make_reference


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    ref = make_reference("gqa2", d)
    model, cfg = load_model(d)
    return ref, model, cfg


PROMPTS = [[1], [5, 9, 2, 33, 4], list(range(20))]


@pytest.mark.parametrize("prompt", PROMPTS)
def test_cached_equals_naive_greedy(setup, prompt):
    _, model, _ = setup
    a = generate_naive(model, prompt, 12)
    b = generate_cached(model, prompt, 12)
    assert a.token_ids == b.token_ids and a.finish_reason == b.finish_reason == "length"


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_matches_transformers_generate(setup, prompt):
    ref, model, _ = setup
    want = ref.generate(
        torch.tensor([prompt]), max_new_tokens=10, do_sample=False, pad_token_id=0, eos_token_id=None
    )[0, len(prompt) :].tolist()
    assert generate_cached(model, prompt, 10).token_ids == want


def test_seeded_sampling_equal_between_paths(setup):
    _, model, _ = setup
    p = SamplingParams(temperature=1.0, top_k=20, seed=3)
    assert (
        generate_naive(model, [4, 8, 15], 10, p).token_ids
        == generate_cached(model, [4, 8, 15], 10, p).token_ids
    )


def test_stop_token_ends_generation(setup):
    _, model, _ = setup
    first = generate_cached(model, [4, 8, 15], 5).token_ids
    out = generate_cached(model, [4, 8, 15], 5, stop_ids=frozenset({first[2]}))
    assert out.finish_reason == "stop" and out.token_ids[-1] == first[2] and len(out.token_ids) <= 3


def test_cache_logits_equal_full_forward(setup):
    _, model, cfg = setup
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    full = model(ids)
    cache = ContiguousKVCache(cfg, 1, 16)
    got = [model(ids[:, :8], torch.arange(8)[None], cache)]
    for i in range(8, 12):
        got.append(model(ids[:, i : i + 1], torch.tensor([[i]]), cache))
    assert (torch.cat(got, 1) - full).abs().max() < 1e-5


def test_empty_prompt_rejected(setup):
    with pytest.raises(ValueError):
        generate_cached(setup[1], [], 3)


def test_row_selection_reads_and_writes_only_chosen_rows(setup):
    _, model, cfg = setup
    cache = ContiguousKVCache(cfg, 4, 16)
    ids = torch.randint(0, cfg.vocab_size, (2, 6))
    cache.use_rows([3, 1])
    got = model(ids, torch.arange(6).expand(2, 6), cache)
    assert (got - model(ids)).abs().max() < 1e-5
    assert cache.k[0][0].abs().sum() == 0 and cache.k[0][2].abs().sum() == 0
    assert cache.k[0][3].abs().sum() > 0 and cache.k[0][1].abs().sum() > 0
