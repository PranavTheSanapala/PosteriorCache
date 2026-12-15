import pytest

from posteriorcache.cache import RadixCache
from posteriorcache.workload import Request


def test_longest_prefix_match_with_partial_edge():
    c = RadixCache(100)
    c.insert_tokens((1, 2, 3, 4, 5), now=0)
    assert c.match_prefix((1, 2, 3, 4, 5, 6)) == 5
    assert c.match_prefix((1, 2, 3, 9)) == 3
    assert c.match_prefix((7,)) == 0


def test_split_shares_common_prefix_storage():
    c = RadixCache(100)
    c.insert_tokens((1, 2, 3, 4), now=0)
    c.insert_tokens((1, 2, 8, 9), now=1)
    assert c.used_tokens == 6  # (1,2) shared + (3,4) + (8,9)
    assert c.match_prefix((1, 2, 8, 9)) == 4
    assert c.match_prefix((1, 2, 3, 4)) == 4


def test_leaf_first_lru_eviction_keeps_shared_root():
    c = RadixCache(7, partial_eviction=False)
    c.insert_tokens((1, 2, 3, 4), now=0)  # root 1,2 + branch 3,4
    c.insert_tokens((1, 2, 5, 6), now=1)
    c.insert_tokens((1, 2, 7, 8), now=2)  # needs 2 tokens: evicts (3,4)
    assert c.match_prefix((1, 2, 3, 4)) == 2
    assert c.match_prefix((1, 2, 5, 6)) == 4
    assert c.match_prefix((1, 2, 7, 8)) == 4
    assert c.used_tokens == 6
    assert c.evicted_tokens == 2


def test_referenced_nodes_are_not_evicted():
    c = RadixCache(6)
    a = Request(0, 0.0, 0, 0, 4, 1, prompt_tokens=(1, 2, 3, 4))
    c.insert(a, now=0)  # pinned until release
    c.insert_tokens((9, 9, 9, 9), now=1)  # only 2 tokens of room
    assert c.match_prefix((1, 2, 3, 4)) == 4
    assert c.match_prefix((9, 9, 9, 9)) == 2
    c.release(a, now=2)
    c.insert_tokens((5, 5, 5, 5), now=3)
    assert c.match_prefix((5, 5, 5, 5)) == 4


def test_release_caches_reply_for_next_turn():
    c = RadixCache(100)
    turn1 = Request(0, 0.0, 0, 2, 1, 2, prompt_tokens=(1, 2, 3), output_tokens=(4, 5))
    c.insert(turn1, now=0)
    c.release(turn1, now=1)
    turn2 = Request(1, 2.0, 0, 2, 4, 1, prompt_tokens=(1, 2, 3, 4, 5, 6))
    assert c.lookup(turn2, now=2) == 5


def test_requires_token_ids():
    with pytest.raises(ValueError):
        RadixCache(10).lookup(Request(0, 0.0, 0, 1, 1, 1), now=0)


def test_partial_eviction_trims_leaf_tail():
    c = RadixCache(8)
    c.insert_tokens((1, 2, 3, 4, 5, 6), now=0)
    c.insert_tokens((9, 9), now=1)  # full: frees 0 tokens, fits exactly
    c.insert_tokens((7, 7, 7), now=2)  # trims 3 tokens off the oldest leaf
    assert c.match_prefix((1, 2, 3, 4, 5, 6)) == 3
    assert c.match_prefix((7, 7, 7)) == 3
    assert c.used_tokens == 8 and c.evicted_tokens == 3


def test_whole_leaf_eviction_when_partial_disabled():
    c = RadixCache(8, partial_eviction=False)
    c.insert_tokens((1, 2, 3, 4, 5, 6), now=0)
    c.insert_tokens((9, 9), now=1)
    c.insert_tokens((7, 7, 7), now=2)
    assert c.match_prefix((1, 2, 3, 4, 5, 6)) == 0
    assert c.evicted_tokens == 6


def test_depth_eviction_prefers_shallow_victims():
    deep_prompt = tuple(range(100, 140))  # leaf (130..139) sits at depth 30
    # Large attn_ratio so the depth effect is visible in a small example.
    c = RadixCache(60, partial_eviction=False, eviction="depth", attn_ratio=0.1)
    c.insert_tokens(deep_prompt, now=0)
    c.insert_tokens(deep_prompt[:30] + (7,) * 10, now=0)  # splits at 30
    c.insert_tokens((5,) * 10, now=1)  # shallow leaf, accessed later
    c.insert_tokens((6,) * 10, now=2)  # forces one 10-token eviction
    # LRU would evict the oldest leaf (a deep branch); depth-aware evicts the
    # cheap-to-recompute shallow (5,)*10 leaf instead.
    assert c.match_prefix(deep_prompt) == 40
    assert c.match_prefix(deep_prompt[:30] + (7,) * 10) == 40
    assert c.match_prefix((5,) * 10) == 0


def test_lru_eviction_would_drop_the_older_deep_branch():
    deep_prompt = tuple(range(100, 140))
    c = RadixCache(60, partial_eviction=False, eviction="lru")
    c.insert_tokens(deep_prompt, now=0)
    c.insert_tokens(deep_prompt[:30] + (7,) * 10, now=0)
    c.insert_tokens((5,) * 10, now=1)
    c.insert_tokens((6,) * 10, now=2)
    assert c.match_prefix((5,) * 10) == 10


def test_invalid_eviction_policy():
    with pytest.raises(ValueError):
        RadixCache(10, eviction="fifo")


def test_lfu_eviction_keeps_frequent_leaf_over_recent_one():
    c = RadixCache(20, partial_eviction=False, eviction="lfu")
    c.insert_tokens((1,) * 10, now=0)
    for t in (1, 2, 3):
        c.match_prefix((1,) * 10, now=t)  # hot leaf, but touched long ago
    c.insert_tokens((2,) * 10, now=4)  # cold leaf, touched most recently
    c.insert_tokens((3,) * 10, now=5)  # forces one eviction
    assert c.match_prefix((1,) * 10) == 10
    assert c.match_prefix((2,) * 10) == 0


def test_lfu_eviction_breaks_ties_by_recency():
    c = RadixCache(20, partial_eviction=False, eviction="lfu")
    c.insert_tokens((1,) * 10, now=0)
    c.insert_tokens((2,) * 10, now=1)
    c.insert_tokens((3,) * 10, now=2)
    assert c.match_prefix((1,) * 10) == 0
    assert c.match_prefix((2,) * 10) == 10


def test_lfu_split_inherits_access_count():
    c = RadixCache(100, eviction="lfu")
    c.insert_tokens((1, 2, 3, 4), now=0)
    c.match_prefix((1, 2, 3, 4), now=1)
    c.insert_tokens((1, 2, 9), now=2)  # splits (1,2,3,4) after two tokens
    upper = c.root.children[1]
    assert upper.key == (1, 2)
    assert upper.children[3].hits == 2
    assert upper.hits >= 2
