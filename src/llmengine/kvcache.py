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


class BlockManager:
    """Fixed pool of KV blocks with a free list. Block ids are indices into the paged cache tensors."""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free: list[int] = list(range(num_blocks - 1, -1, -1))  # pop() gives the lowest id first

    @property
    def num_free(self) -> int:
        return len(self.free)

    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    def allocate(self) -> int:
        if not self.free:
            raise MemoryError("no free KV blocks")
        return self.free.pop()

    def release(self, block: int) -> None:
        if block in self.free:
            raise ValueError(f"double free of block {block}")
        self.free.append(block)


class PagedKVCache:
    """K/V stored in fixed-size blocks; each sequence owns a table of block ids (step S5).

    Writing needs only (block, offset). Reading gathers a sequence's blocks into a contiguous tensor,
    which costs a copy per layer per step: that is the price paid for not reserving max length per request.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        num_blocks: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        shape = (num_blocks, cfg.num_kv_heads, block_size, cfg.head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]
        self.block_size = block_size
        self.num_blocks = num_blocks
        self._tables: list[list[int]] = []
        self.visible_len = 0

    def bind(self, tables: list[list[int]]) -> None:
        """Block tables of the sequences in the next forward pass, in batch order."""
        self._tables = tables

    def set_positions(self, positions: torch.Tensor) -> None:
        bs = self.block_size
        width = max(len(t) for t in self._tables)
        table = torch.zeros(len(self._tables), width, dtype=torch.long)
        for i, t in enumerate(self._tables):
            table[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        blk = positions // bs
        if int(blk.max()) >= width:
            raise IndexError("position beyond the blocks allocated to a sequence")
        self._wblock = table.gather(1, blk)
        self._woff = positions % bs
        self.visible_len = int(positions.max()) + 1
        self._read = table[:, : -(-self.visible_len // bs)]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kb, vb = self.k[layer], self.v[layer]
        kb[self._wblock, :, self._woff] = k.permute(0, 2, 1, 3)
        vb[self._wblock, :, self._woff] = v.permute(0, 2, 1, 3)
        n = self.visible_len
        b, nb = self._read.shape

        def gather(buf: torch.Tensor) -> torch.Tensor:
            g = buf[self._read]  # (B, nb, H, bs, D)
            return g.permute(0, 2, 1, 3, 4).reshape(b, buf.shape[1], nb * self.block_size, -1)[:, :, :n]

        return gather(kb), gather(vb)

    def bytes_used(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)
