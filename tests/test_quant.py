import pytest
import torch
from torch import nn

from llmengine.evaluation import greedy_agreement, perplexity
from llmengine.loader import load_model
from llmengine.quant import (
    INT4_GROUP,
    QuantLinear,
    dequantize_int4,
    dequantize_int8,
    quantize_int4,
    quantize_int8,
    quantize_model,
    weight_bytes,
)
from refmodel import make_reference


def test_int8_error_within_half_step():
    torch.manual_seed(0)
    w = torch.randn(20, 64)
    q, s = quantize_int8(w)
    assert q.dtype == torch.int8 and q.abs().max() <= 127
    err = (dequantize_int8(q, s, torch.float32) - w).abs()
    assert (err <= s[:, None] / 2 + 1e-6).all()


@pytest.mark.parametrize("in_f", [128, 256, 200, 130])
def test_int4_roundtrip_and_packing(in_f):
    torch.manual_seed(1)
    w = torch.randn(12, in_f)
    packed, s = quantize_int4(w)
    assert packed.dtype == torch.uint8 and packed.shape[1] == -(-in_f // INT4_GROUP) * INT4_GROUP // 2
    back = dequantize_int4(packed, s, in_f, torch.float32)
    assert back.shape == w.shape
    groups = -(-in_f // INT4_GROUP)
    step = s.repeat_interleave(INT4_GROUP, dim=1)[:, :in_f]
    assert (back - w).abs().le(step / 2 + 1e-6).all()
    assert groups == s.shape[1]


def test_int4_uses_all_sixteen_levels():
    w = torch.linspace(-1, 1, 128)[None].repeat(4, 1)
    packed, _ = quantize_int4(w)
    levels = torch.unique(torch.cat([packed & 0xF, packed >> 4]))
    assert len(levels) >= 15


def test_zero_weights_do_not_divide_by_zero():
    packed, s = quantize_int4(torch.zeros(3, 128))
    assert torch.isfinite(dequantize_int4(packed, s, 128, torch.float32)).all()
    q, s8 = quantize_int8(torch.zeros(3, 8))
    assert (dequantize_int8(q, s8, torch.float32) == 0).all()


@pytest.mark.parametrize("bits", [4, 8])
def test_quant_linear_close_to_linear_and_keeps_bias(bits):
    torch.manual_seed(2)
    lin = nn.Linear(256, 32, bias=True)
    ql = QuantLinear(lin, bits)
    x = torch.randn(5, 256)
    rel = (ql(x) - lin(x)).norm() / lin(x).norm()
    assert rel < (0.02 if bits == 8 else 0.15)
    assert torch.equal(ql.bias, lin.bias)


def test_bits_validated():
    with pytest.raises(ValueError):
        QuantLinear(nn.Linear(4, 4), 3)


@pytest.fixture(scope="module")
def fp_and_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("q")
    make_reference("wide_head", d, vocab=97)
    return d


@pytest.mark.parametrize("bits,min_ratio", [(8, 3.0), (4, 4.5)])
def test_memory_shrinks_on_projections(tmp_path_factory, bits, min_ratio):
    # a model whose projections dominate (not the embedding) so the ratio is visible
    from transformers import LlamaConfig, LlamaForCausalLM

    d = tmp_path_factory.mktemp("big")
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        tie_word_embeddings=True,
    )
    LlamaForCausalLM(cfg).save_pretrained(d, safe_serialization=True)
    model, _ = load_model(d)
    before = weight_bytes(model)
    quantize_model(model, bits)
    proj_before = sum(p.numel() * 4 for n, p in LlamaForCausalLM(cfg).named_parameters() if "proj" in n)
    after_proj = sum(m.weight_bytes() for m in model.modules() if isinstance(m, QuantLinear))
    assert proj_before / after_proj >= min_ratio
    assert weight_bytes(model) < before


def test_quantized_model_logits_and_agreement(fp_and_dir):
    fp, cfg = load_model(fp_and_dir)
    q8, _ = load_model(fp_and_dir)
    quantize_model(q8, 8)
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    rel = (q8(ids) - fp(ids)).norm() / fp(ids).norm()
    assert rel < 0.05
    prompts = [torch.randint(0, cfg.vocab_size, (6,)).tolist() for _ in range(4)]
    assert greedy_agreement(fp, fp, prompts, 5) == 1.0
    assert greedy_agreement(fp, q8, prompts, 5) >= 0.7


def test_perplexity_is_finite_and_close_for_int8(fp_and_dir):
    fp, cfg = load_model(fp_and_dir)
    q8, _ = load_model(fp_and_dir)
    quantize_model(q8, 8)
    ids = torch.randint(0, cfg.vocab_size, (300,)).tolist()
    a, b = perplexity(fp, ids, 64), perplexity(q8, ids, 64)
    assert 1 < a < 1e4 and abs(b - a) / a < 0.05
