"""Contiguous KV cache (step S2): one preallocated tensor pair per layer, one row per sequence."""

from __future__ import annotations

from typing import Protocol

import torch

from .config import ModelConfig


class KVStore(Protocol):
    """What attention needs from a cache: store new K/V, return all K/V visible to the queries."""

    capacity: int

    def set_positions(self, positions: torch.Tensor) -> None: ...

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...


class ContiguousKVCache:
    """K/V for ``batch`` sequences, each up to ``capacity`` tokens.

    ``update`` writes the new keys at the positions recorded by ``set_positions`` and returns the whole
    buffer; the attention mask (slot <= query position) hides unused slots, so no slicing is needed.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        batch: int,
        capacity: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        shape = (batch, cfg.num_kv_heads, capacity, cfg.head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.capacity = capacity
        self.batch = batch
        self._write_at = torch.zeros(batch, 1, dtype=torch.long, device=device)

    def set_positions(self, positions: torch.Tensor) -> None:
        """Absolute positions (B, T) of the tokens about to be written."""
        self._write_at = positions

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, h, t, d = k.shape
        idx = self._write_at[:, None, :, None].expand(b, h, t, d)
        self.k[layer].scatter_(2, idx, k)
        self.v[layer].scatter_(2, idx, v)
        return self.k[layer], self.v[layer]

    def bytes_used(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)
