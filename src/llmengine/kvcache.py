"""Contiguous KV cache (S2): one preallocated tensor pair per layer, one row per sequence slot."""

from __future__ import annotations

import array
import hashlib
from collections import OrderedDict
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
        self.rows = None if rows is None else torch.as_tensor(rows, dtype=torch.long, device=self.k[0].device)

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


def chain_hash(prev: bytes, tokens: list[int]) -> bytes:
    """Hash of a full block that also depends on every earlier block (so equal hash = equal prefix)."""
    h = hashlib.sha256(prev)
    h.update(array.array("i", tokens).tobytes())
    return h.digest()[:16]


class BlockManager:
    """Fixed pool of KV blocks with reference counts and an optional prefix cache.

    A block is *free* (never cached, or evicted), *in use* (ref > 0) or *cached-free* (ref == 0 but still
    holding a registered full block, kept in LRU order so a later request with the same prefix can reuse it).
    ``allocate`` takes plain free blocks first and evicts the least recently used cached block only when
    it must, so a cached prefix survives as long as memory allows.
    """

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free: list[int] = list(range(num_blocks - 1, -1, -1))  # pop() gives the lowest id first
        self.ref = [0] * num_blocks
        self.lru: OrderedDict[int, None] = OrderedDict()
        self.by_hash: dict[bytes, int] = {}
        self.hash_of: dict[int, bytes] = {}
        self.evictions = 0

    @property
    def num_free(self) -> int:
        """Blocks that can be handed out right now (free plus evictable cached)."""
        return len(self.free) + len(self.lru)

    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    def allocate(self) -> int:
        if self.free:
            b = self.free.pop()
        elif self.lru:
            b, _ = self.lru.popitem(last=False)
            del self.by_hash[self.hash_of.pop(b)]
            self.evictions += 1
        else:
            raise MemoryError("no free KV blocks")
        self.ref[b] = 1
        return b

    def release(self, block: int) -> None:
        if self.ref[block] <= 0:
            raise ValueError(f"double free of block {block}")
        self.ref[block] -= 1
        if self.ref[block] == 0:
            if block in self.hash_of:
                self.lru[block] = None  # most recently used end
            else:
                self.free.append(block)

    def lookup(self, h: bytes) -> int | None:
        """Take a reference on the cached block with this hash, if there is one."""
        b = self.by_hash.get(h)
        if b is None:
            return None
        if self.ref[b] == 0:
            del self.lru[b]
        self.ref[b] += 1
        return b

    def register(self, block: int, h: bytes) -> None:
        """Make a full, in-use block findable by its hash (first writer wins)."""
        if h in self.by_hash or block in self.hash_of:
            return
        self.by_hash[h] = block
        self.hash_of[block] = h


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
        self.device = torch.device(device)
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
        table = table.to(self.device)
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
