from posteriorcache.cache import BlockHashCache
from posteriorcache.cache.blockhash import chain_hashes
from posteriorcache.workload import Request


def test_chain_hash_depends_on_whole_prefix():
    a = chain_hashes([1, 2, 3, 4], 2)
    b = chain_hashes([9, 2, 3, 4], 2)
    assert len(a) == 2
    assert a[1] != b[1]  # same second block, different history
    assert chain_hashes([1, 2, 3], 2) == a[:1]  # partial block ignored


def test_hits_only_on_whole_blocks():
    c = BlockHashCache(64, block_size=4)
    c.insert_tokens(range(10))
    assert c.match_prefix(list(range(10))) == 8
    assert c.match_prefix(list(range(6)) + [99, 99]) == 4


def test_evicts_chain_tail_before_root():
    c = BlockHashCache(8, block_size=4)  # 2 blocks
    c.insert_tokens([1] * 4 + [2] * 4)
    c.insert_tokens([1] * 4 + [3] * 4)  # evicts the [2]* tail, keeps shared root
    assert c.match_prefix([1] * 4 + [3] * 4) == 8
    assert c.match_prefix([1] * 4 + [2] * 4) == 4
    assert c.evicted_blocks == 1


def test_pinned_blocks_survive_until_release():
    c = BlockHashCache(8, block_size=4)
    r = Request(0, 0.0, 0, 0, 8, 1, prompt_tokens=tuple([5] * 8), output_tokens=(6,))
    c.insert(r, now=0)
    c.insert_tokens([7] * 8)
    assert c.match_prefix([5] * 8) == 8
    assert c.match_prefix([7] * 8) == 0
    c.release(r, now=1)
    c.insert_tokens([7] * 8)
    assert c.match_prefix([7] * 8) == 8


def test_insert_never_evicts_its_own_chain():
    c = BlockHashCache(8, block_size=4)  # 2 blocks
    c.insert_tokens(list(range(12)))  # 3 blocks: only the first 2 fit
    assert c.match_prefix(list(range(12))) == 8
    c.insert_tokens([50] * 12)  # evicts the old chain, never its own blocks
    assert c.match_prefix([50] * 12) == 8
