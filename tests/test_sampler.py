import pytest
import torch

from llmengine.sampler import SamplingParams, filtered_probs, make_generator, sample

LOGITS = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0, -3.0])


def test_greedy_is_argmax():
    assert sample(LOGITS, SamplingParams()) == 0


def test_temperature_matches_softmax():
    p = filtered_probs(LOGITS, SamplingParams(temperature=0.5))
    assert torch.allclose(p, torch.softmax(LOGITS / 0.5, -1))


def test_top_k_keeps_exactly_k():
    p = filtered_probs(LOGITS, SamplingParams(temperature=1.0, top_k=3))
    assert (p > 0).sum() == 3 and torch.isclose(p.sum(), torch.tensor(1.0))
    assert set(p.nonzero().flatten().tolist()) == {0, 1, 2}


def test_top_p_keeps_smallest_prefix():
    base = torch.softmax(LOGITS, -1)
    p = filtered_probs(LOGITS, SamplingParams(temperature=1.0, top_p=0.7))
    n = int((p > 0).sum())
    assert base[:n].sum() >= 0.7 and base[: n - 1].sum() < 0.7
    assert torch.isclose(p.sum(), torch.tensor(1.0))


def test_top_p_tiny_still_keeps_one_token():
    p = filtered_probs(LOGITS, SamplingParams(temperature=1.0, top_p=1e-6))
    assert (p > 0).sum() == 1 and p[0] == 1


def test_seed_reproducible_and_different_seeds_differ():
    params = SamplingParams(temperature=1.5, seed=7)

    def run(seed):
        g = make_generator(seed)
        return [sample(LOGITS, params, g) for _ in range(40)]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_empirical_frequencies_follow_distribution():
    params = SamplingParams(temperature=1.0, top_k=3)
    g = make_generator(1)
    draws = torch.tensor([sample(LOGITS, params, g) for _ in range(6000)])
    freq = torch.bincount(draws, minlength=6) / 6000
    assert torch.allclose(freq, filtered_probs(LOGITS, params), atol=0.03)


@pytest.mark.parametrize("kw", [{"temperature": -1}, {"top_k": -1}, {"top_p": 0}, {"top_p": 1.5}])
def test_invalid_params(kw):
    with pytest.raises(ValueError):
        SamplingParams(**kw)
