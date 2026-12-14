"""Contiguous KV cache (S2): one preallocated tensor pair per layer, one row per sequence slot."""

from __future__ import annotations

from typing import Protocol

import torch

from .config import ModelConfig


class KVStore(Protocol):
    """What attention needs from a cache."""

    visible_len: int  # number of key slots attention must look at for this step

    def set_positions(self, positions: torch.Tensor) -> None: ...

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...


class ContiguousKVCache:
    """K/V for ``batch`` sequence slots, each up to ``capacity`` tokens.

    A forward pass normally covers all slots in order. ``use_rows`` restricts it to some slots (this is how
    continuous batching runs only the active requests). Writes go to the absolute positions given to
    ``set_positions``; reads return slots ``0..max(position)`` of the selected rows, and the attention mask
    (slot <= query position) hides what is not filled for a given row.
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
        self.rows: torch.Tensor | None = None
        self.visible_len = capacity
        self._pos = torch.zeros(batch, 1, dtype=torch.long, device=device)

    def use_rows(self, rows: list[int] | torch.Tensor | None) -> None:
        self.rows = None if rows is None else torch.as_tensor(rows, dtype=torch.long)

    def set_positions(self, positions: torch.Tensor) -> None:
        """Absolute positions (B, T) of the tokens about to be written; B matches the selected rows."""
        if int(positions.max()) >= self.capacity:
            raise IndexError("position beyond cache capacity")
        self._pos = positions
        self.visible_len = int(positions.max()) + 1

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kb, vb = self.k[layer], self.v[layer]
        n = self.visible_len
        if self.rows is None:
            idx = self._pos[:, None, :, None].expand_as(k)
            kb.scatter_(2, idx, k)
            vb.scatter_(2, idx, v)
            return kb[:, :, :n], vb[:, :, :n]
        rows = self.rows[:, None]
        kb[rows, :, self._pos] = k.permute(0, 2, 1, 3)
        vb[rows, :, self._pos] = v.permute(0, 2, 1, 3)
        return kb[self.rows, :, :n], vb[self.rows, :, :n]

    def bytes_used(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)
