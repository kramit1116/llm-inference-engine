"""Weight-only quantization (S7): per-channel int8 and group-wise int4 (packed two per byte).

Weights are stored small and expanded to the compute dtype inside ``forward``. This saves memory but, on
CPU without fused kernels, adds an expansion step per layer per token, so it can be slower than fp32. The
benchmark reports both memory and speed. Activations stay in floating point.
"""

from __future__ import annotations

import torch
from torch import nn

from .model import Block, Transformer

INT4_GROUP = 128


def quantize_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel int8. w: (out, in) -> (int8 (out, in), scale (out,))."""
    scale = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-12)
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return q.to(dtype) * scale.to(dtype)[:, None]


def quantize_int4(w: torch.Tensor, group: int = INT4_GROUP) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-wise int4. Returns (packed uint8 (out, ceil(in/2)), scales (out, n_groups)).

    The input dimension is zero-padded to a multiple of ``group`` (and so is even). Values are stored with an
    offset of 8 (range 0..15); the low nibble holds the even column, the high nibble the odd one.
    """
    out_f, in_f = w.shape
    pad = (-in_f) % group
    if pad:
        w = torch.cat([w, w.new_zeros(out_f, pad)], dim=1)
    g = w.reshape(out_f, -1, group)
    scale = (g.abs().amax(dim=2) / 7.0).clamp(min=1e-12)
    q = torch.round(g / scale[:, :, None]).clamp(-8, 7).to(torch.int16) + 8
    q = q.reshape(out_f, -1).to(torch.uint8)
    packed = q[:, 0::2] | (q[:, 1::2] << 4)
    return packed, scale


def dequantize_int4(
    packed: torch.Tensor, scale: torch.Tensor, in_features: int, dtype: torch.dtype, group: int = INT4_GROUP
) -> torch.Tensor:
    out_f = packed.shape[0]
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = (packed >> 4).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=2).reshape(out_f, -1)
    w = q.reshape(out_f, -1, group).to(dtype) * scale.to(dtype)[:, :, None]
    return w.reshape(out_f, -1)[:, :in_features]


class QuantLinear(nn.Module):
    qweight: torch.Tensor
    scale: torch.Tensor

    def __init__(self, linear: nn.Linear, bits: int, group: int = INT4_GROUP) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.bits = bits
        self.group = group
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w = linear.weight.detach().to(torch.float32)
        if bits == 8:
            q, s = quantize_int8(w)
        else:
            q, s = quantize_int4(w, group)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", s)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())

    def dequantized(self, dtype: torch.dtype) -> torch.Tensor:
        if self.bits == 8:
            return dequantize_int8(self.qweight, self.scale, dtype)
        return dequantize_int4(self.qweight, self.scale, self.in_features, dtype, self.group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.dequantized(x.dtype), self.bias)

    def weight_bytes(self) -> int:
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scale.numel() * self.scale.element_size()
        )


def quantize_model(model: Transformer, bits: int, group: int = INT4_GROUP) -> Transformer:
    """Replace every attention and MLP projection by a QuantLinear (in place). Embeddings, the tied LM head
    and norms stay in floating point: the embedding table is large but accessed by lookup, and quantizing the
    head hurts quality most."""
    for layer in model.layers:
        assert isinstance(layer, Block)
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, QuantLinear(child, bits, group))
    return model


def weight_bytes(model: nn.Module) -> int:
    """Bytes of all parameters and buffers (a tied weight is counted once)."""
    seen: set[int] = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total
