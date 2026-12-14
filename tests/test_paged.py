import pytest
import torch

from llmengine.kvcache import BlockManager, PagedKVCache
from llmengine.loader import load_model
from refmodel import make_reference


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    make_reference("gqa2", d)
    return load_model(d)


def test_block_manager_allocates_and_frees():
    bm = BlockManager(3, 16)
    a, b, c = bm.allocate(), bm.allocate(), bm.allocate()
    assert sorted([a, b, c]) == [0, 1, 2] and bm.num_free == 0
    with pytest.raises(MemoryError):
        bm.allocate()
    bm.release(b)
    assert bm.allocate() == b
    with pytest.raises(ValueError):
        bm.release(a)
        bm.release(a)


def test_blocks_for():
    bm = BlockManager(4, 16)
    assert [bm.blocks_for(n) for n in (0, 1, 16, 17, 32, 33)] == [0, 1, 1, 2, 2, 3]


def test_paged_forward_equals_dense_with_scattered_blocks(model):
    m, cfg = model
    ids = torch.randint(0, cfg.vocab_size, (2, 40))
    want = m(ids)
    cache = PagedKVCache(cfg, num_blocks=12, block_size=16)
    tables = [[7, 2, 9], [0, 11, 4]]  # deliberately not contiguous or ordered
    cache.bind(tables)
    got = m(ids, torch.arange(40).expand(2, 40), cache)
    assert (got - want).abs().max() < 1e-5
    # decode step with a row at a different length than the other
    nxt = torch.randint(0, cfg.vocab_size, (2, 1))
    cache.bind(tables)
    step = m(nxt, torch.tensor([[40], [40]]), cache)
    full = m(torch.cat([ids, nxt], 1))[:, -1:]
    assert (step - full).abs().max() < 1e-5


def test_writing_past_allocated_blocks_is_an_error(model):
    m, cfg = model
    cache = PagedKVCache(cfg, 4, 16)
    cache.bind([[0]])
    with pytest.raises(IndexError):
        m(torch.zeros(1, 17, dtype=torch.long), torch.arange(17)[None], cache)
