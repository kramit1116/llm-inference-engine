import pytest
import torch

from llmengine.generate import generate_cached
from llmengine.loader import load_model
from llmengine.sampler import SamplingParams
from llmengine.speculative import generate_speculative, verify
from refmodel import make_reference


def _dist(v, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(v, generator=g) * 1.5, -1)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_verify_preserves_target_distribution_single_position(seed):
    """Whatever the draft distribution q is, the first emitted token is distributed as p."""
    v = 5
    p, q = _dist(v, seed), _dist(v, seed + 10)
    gen = torch.Generator().manual_seed(123)
    counts = torch.zeros(v)
    n = 40000
    for _ in range(n):
        d = int(torch.multinomial(q, 1, generator=gen))
        acc, nxt = verify([d], q[None], torch.stack([p, p]), gen)
        counts[d if acc == 1 else nxt] += 1
    assert torch.allclose(counts / n, p, atol=0.012)


def test_verify_joint_distribution_two_positions():
    v = 3
    p = [_dist(v, 3), _dist(v, 4), _dist(v, 5)]
    q = [_dist(v, 6), _dist(v, 7)]
    gen = torch.Generator().manual_seed(9)
    joint = torch.zeros(v, v)
    n = 40000
    for _ in range(n):
        d = [int(torch.multinomial(q[i], 1, generator=gen)) for i in range(2)]
        acc, nxt = verify(d, torch.stack(q), torch.stack(p), gen)
        toks = d[:acc] + [nxt]
        if len(toks) == 1:  # need a second token: continue from the next position's target distribution
            toks.append(int(torch.multinomial(p[1], 1, generator=gen)))
        joint[toks[0], toks[1]] += 1
    want = p[0][:, None] * p[1][None, :]
    assert torch.allclose(joint / n, want, atol=0.012)


def test_verify_greedy_is_exact_match_rule():
    v = 4
    p = torch.nn.functional.one_hot(torch.tensor([2, 1, 3]), v).float()
    q = torch.nn.functional.one_hot(torch.tensor([2, 0]), v).float()
    assert verify([2, 0], q, p, None) == (1, 1)  # second draft disagrees: take the target's token
    q2 = torch.nn.functional.one_hot(torch.tensor([2, 1]), v).float()
    assert verify([2, 1], q2, p, None) == (2, 3)  # all accepted: bonus token is the target's argmax


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    t, d = tmp_path_factory.mktemp("t"), tmp_path_factory.mktemp("d")
    make_reference("gqa2", t, seed=0)
    make_reference("mha", d, seed=1)  # a different, smaller random model: a poor draft
    return load_model(t)[0], load_model(d)[0]


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("prompt", [[1], [4, 8, 15, 16, 23, 42]])
def test_greedy_equals_target_alone(pair, k, prompt):
    target, draft = pair
    want = generate_cached(target, prompt, 14).token_ids
    got, stats = generate_speculative(target, draft, prompt, 14, k=k)
    assert got.token_ids == want
    assert stats.proposed == stats.rounds * k


def test_draft_identical_to_target_accepts_everything(pair):
    target, _ = pair
    got, stats = generate_speculative(target, target, [3, 1, 4], 13, k=4)
    assert got.token_ids == generate_cached(target, [3, 1, 4], 13).token_ids
    assert stats.acceptance_rate == 1.0 and stats.tokens_per_target_forward > 3


def test_stop_token_and_length_limit(pair):
    target, draft = pair
    full = generate_cached(target, [5, 6], 12).token_ids
    stop = frozenset({full[4]})
    got, _ = generate_speculative(target, draft, [5, 6], 12, k=3, stop_ids=stop)
    assert got.finish_reason == "stop" and got.token_ids == full[: full.index(full[4]) + 1]
    for n in (1, 2, 7):
        assert len(generate_speculative(target, draft, [5, 6], n, k=4)[0].token_ids) == n


def test_sampling_is_seed_reproducible(pair):
    target, draft = pair
    p = SamplingParams(temperature=1.0, top_k=20, seed=4)
    a = generate_speculative(target, draft, [2, 3], 16, k=3, params=p)[0].token_ids
    b = generate_speculative(target, draft, [2, 3], 16, k=3, params=p)[0].token_ids
    assert a == b and len(a) == 16


def test_sampled_token_frequencies_match_target_only(pair):
    """Second generated token: speculative sampling and plain target sampling give the same distribution.

    top_k=3 keeps the support small (at most 9 outcomes for two tokens), so 1,200 samples per side are
    enough to see a real bias; the noise floor of the total-variation distance is about 0.05.
    """
    target, draft = pair
    prompt = [7, 7, 7]
    n = 1200
    spec = torch.zeros(target.cfg.vocab_size)
    plain = torch.zeros(target.cfg.vocab_size)
    for s in range(n):
        sp = SamplingParams(temperature=1.5, top_k=3, seed=s)
        spec[generate_speculative(target, draft, prompt, 2, k=2, params=sp)[0].token_ids[1]] += 1
        sp2 = SamplingParams(temperature=1.5, top_k=3, seed=100_000 + s)
        plain[generate_cached(target, prompt, 2, sp2).token_ids[1]] += 1
    assert 0.5 * (spec / n - plain / n).abs().sum() < 0.1


def test_invalid_arguments(pair):
    target, draft = pair
    with pytest.raises(ValueError):
        generate_speculative(target, draft, [], 5)
    with pytest.raises(ValueError):
        generate_speculative(target, draft, [1], 5, k=0)


def test_expected_tokens_formula():
    from llmengine.speculative import expected_tokens_per_round as e

    assert e(0.0, 4) == 1.0 and e(1.0, 4) == 5.0
    assert abs(e(0.5, 2) - 1.75) < 1e-12  # 1 + 0.5 + 0.25


def test_per_position_acceptance_matches_known_rate_and_formula():
    """With a draft whose per-token acceptance is known (here p/q = 0.7 everywhere), the estimate recovers it
    and Leviathan's formula agrees with the measured tokens per round (accepted + rounds) / rounds."""
    from llmengine.speculative import SpecStats, expected_tokens_per_round

    v, k = 4, 4
    q = torch.full((v,), 1 / v)
    # p(d)/q(d) < 1 for tokens 0..2 (rejections possible) and 0 for token 3
    p = torch.tensor([0.7, 0.7, 0.7, 0.0]) * q
    p = p / p.sum()
    gen = torch.Generator().manual_seed(7)
    stats = SpecStats()
    for _ in range(6000):
        drafts = [int(torch.multinomial(q, 1, generator=gen)) for _ in range(k)]
        n, _ = verify(drafts, q.expand(k, v), p.expand(k + 1, v), gen)
        stats.rounds += 1
        stats.proposed += k
        stats.accepted += n
        stats.rejections += 1 if n < k else 0
    per_pos = stats.per_position_acceptance
    true_alpha = float((torch.minimum(p, q)).sum())  # P(accept one proposal) = sum_x min(p, q)
    assert per_pos == pytest.approx(true_alpha, abs=0.02)
    measured = (stats.accepted + stats.rounds) / stats.rounds
    assert expected_tokens_per_round(per_pos, k) == pytest.approx(measured, rel=0.03)
    # the naive accepted/proposed is lower and does not reproduce the measurement
    assert stats.acceptance_rate < per_pos
    assert expected_tokens_per_round(stats.acceptance_rate, k) < measured * 0.95
