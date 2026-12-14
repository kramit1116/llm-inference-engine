import pytest
import torch
from refmodel import SHAPES, make_reference

from llmengine.loader import load_model

TOL = 1e-3  # design.md 3.1: fp32 max absolute logit difference


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("seq", [1, 7, 64])
def test_logits_match_reference(shape, seq, tmp_path):
    ref = make_reference(shape, tmp_path)
    ours, cfg = load_model(tmp_path)
    ids = torch.randint(0, cfg.vocab_size, (2, seq))
    with torch.no_grad():
        want = ref(ids).logits
        got = ours(ids)
    assert got.shape == want.shape
    assert (got - want).abs().max().item() < TOL
    assert torch.equal(got.argmax(-1), want.argmax(-1))


def test_rope_is_relative_but_gaps_matter(tmp_path):
    make_reference("gqa2", tmp_path)
    ours, cfg = load_model(tmp_path)
    ids = torch.randint(0, cfg.vocab_size, (1, 5))
    with torch.no_grad():
        base = ours(ids)
        shifted = ours(ids, positions=torch.arange(10, 15)[None])
        gapped = ours(ids, positions=torch.tensor([[0, 1, 2, 3, 9]]))
    assert (base - shifted).abs().max() < 1e-4  # a uniform shift changes nothing
    assert (base[:, -1] - gapped[:, -1]).abs().max() > 1e-3  # a changed distance does


def test_missing_tensor_is_an_error(tmp_path):
    from safetensors.torch import load_file, save_file

    make_reference("mha", tmp_path)
    f = tmp_path / "model.safetensors"
    state = load_file(str(f))
    state.pop("model.norm.weight")
    save_file(state, str(f))
    with pytest.raises(ValueError, match="missing"):
        load_model(tmp_path)


def test_unsupported_architecture():
    from llmengine.config import ModelConfig

    with pytest.raises(ValueError, match="unsupported"):
        ModelConfig.from_hf({"architectures": ["GPT2LMHeadModel"]})
