"""Radix-tree KV cache with longest-prefix matching (SGLang RadixAttention style).

Cached token sequences live in a compressed trie: each edge holds a run of
token ids, and a path from the root spells out a cached prefix. Because causal
attention makes a prefix's KV tensors independent of what follows it, any
request can reuse the KV of its longest cached prefix, including earlier turns
of its own conversation.

Eviction is leaf-first LRU: only leaves that no running request references can
be evicted, so shared roots (system prompts, tool schemas) outlive the
conversation branches hanging off them.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Sequence

from ..workload import Request

_tick = itertools.count()


class _Node:
    __slots__ = ("key", "children", "parent", "last_access", "ref_count", "start", "h", "hits")

    def __init__(self, key: tuple[int, ...], parent: _Node | None, now: float, start: int = 0):
        self.key = key
        self.children: dict[int, _Node] = {}
        self.parent = parent
        self.last_access = now
        self.ref_count = 0
        self.start = start  # position of key[0] in the full sequence
        self.h = now  # eviction priority (lowest is evicted first)
        self.hits = 0  # accesses, for LFU eviction


class RadixCache:
    """Token-level prefix cache with a capacity measured in tokens."""

    def __init__(
        self,
        capacity_tokens: int,
        partial_eviction: bool = True,
        eviction: str = "lru",
        attn_ratio: float = 3.7e-5,
    ):
        """
        Args:
            capacity_tokens: KV capacity in tokens.
            partial_eviction: trim only as many tokens as needed from the tail
                of the least recently used leaf, instead of dropping the whole
                leaf (often an entire conversation branch).
            eviction: "lru", or "depth" for compute-aware Greedy-Dual eviction:
                a leaf's priority is ``L + c`` where ``c`` is the per-token cost
                to recompute it (``1 + attn_ratio * mean position``, so deep
                tokens are dearer) and ``L`` rises to each evicted priority, which
                ages entries that are not reused. "lfu" evicts the leaf with the
                fewest accesses (ties: least recent); a token-level LFU baseline.
            attn_ratio: attention cost per context token relative to a token's
                linear-layer cost (see ``CostModel.prefill_s_per_attn_pair``).
        """
        if eviction not in ("lru", "depth", "lfu"):
            raise ValueError("eviction must be 'lru', 'depth' or 'lfu'")
        self.eviction = eviction
        self.attn_ratio = attn_ratio
        self._inflation = 0.0
        if capacity_tokens < 0:
            raise ValueError("capacity_tokens must be non-negative")
        self.capacity_tokens = capacity_tokens
        self.partial_eviction = partial_eviction
        self.root = _Node((), None, 0.0)
        self.used_tokens = 0
        self.evicted_tokens = 0
        self._locks: dict[int, _Node] = {}  # request id -> deepest locked node

    # ------------------------------------------------------------------ core
    def match_prefix(self, tokens: Sequence[int], now: float | None = None) -> int:
        """Length of the longest cached prefix of ``tokens``."""
        node, matched = self.root, 0
        while matched < len(tokens):
            child = node.children.get(tokens[matched])
            if child is None:
                break
            n = _common_len(child.key, tokens, matched)
            if now is not None:
                self._touch(child, now)
            matched += n
            if n < len(child.key):
                break
            node = child
        return matched

    def insert_tokens(self, tokens: Sequence[int], now: float) -> _Node:
        """Cache ``tokens`` (as much as fits) and return the deepest node."""
        tokens = tuple(tokens)
        node, pos = self.root, 0
        while pos < len(tokens):
            node.last_access = now
            child = node.children.get(tokens[pos])
            if child is None:
                break
            n = _common_len(child.key, tokens, pos)
            if n < len(child.key):
                child = self._split(child, n)
            self._touch(child, now)
            node, pos = child, pos + n

        remainder = tokens[pos:]
        if remainder:
            # Pin the path so eviction cannot remove the node we attach to.
            self._lock(node, +1)
            self._evict(len(remainder))
            self._lock(node, -1)
            room = self.capacity_tokens - self.used_tokens
            remainder = remainder[: max(room, 0)]
        if remainder:
            leaf = _Node(remainder, node, now, start=pos)
            self._touch(leaf, now)
            node.children[remainder[0]] = leaf
            self.used_tokens += len(remainder)
            node = leaf
        return node

    # --------------------------------------------------- simulator protocol
    def lookup(self, request: Request, now: float) -> int:
        return self.match_prefix(_prompt(request), now)

    def insert(self, request: Request, now: float) -> None:
        node = self.insert_tokens(_prompt(request), now)
        self._lock(node, +1)
        self._locks[request.id] = node

    def release(self, request: Request, now: float) -> None:
        node = self._locks.pop(request.id, None)
        if node is not None:
            self._lock(node, -1)
        if request.output_tokens is not None:
            # The reply becomes history for the session's next turn.
            self.insert_tokens(_prompt(request) + tuple(request.output_tokens), now)

    # --------------------------------------------------------------- helpers
    def _split(self, child: _Node, n: int) -> _Node:
        """Split ``child``'s edge after ``n`` tokens; return the new upper node."""
        parent = child.parent
        upper = _Node(child.key[:n], parent, child.last_access, start=child.start)
        upper.ref_count = child.ref_count
        upper.h = child.h
        upper.hits = child.hits
        child.start += n
        parent.children[upper.key[0]] = upper
        child.key = child.key[n:]
        child.parent = upper
        upper.children[child.key[0]] = child
        return upper

    def _touch(self, node: _Node, now: float) -> None:
        node.last_access = now
        node.hits += 1
        if self.eviction == "lru":
            node.h = now
        elif self.eviction == "lfu":
            node.h = (node.hits, now)
        else:
            mean_pos = node.start + len(node.key) / 2
            node.h = self._inflation + 1.0 + self.attn_ratio * mean_pos

    def _lock(self, node: _Node, delta: int) -> None:
        while node is not None and node is not self.root:
            node.ref_count += delta
            node = node.parent

    def _evict(self, needed: int) -> None:
        if self.used_tokens + needed <= self.capacity_tokens:
            return
        heap = [(n.h, next(_tick), n) for n in self._leaves() if n.ref_count == 0]
        heapq.heapify(heap)
        while heap and self.used_tokens + needed > self.capacity_tokens:
            priority, _, leaf = heapq.heappop(heap)
            if self.eviction == "depth":
                self._inflation = max(self._inflation, priority)
            excess = self.used_tokens + needed - self.capacity_tokens
            if self.partial_eviction and excess < len(leaf.key):
                # KV is prefix-ordered, so dropping the tail keeps the head valid.
                leaf.key = leaf.key[: len(leaf.key) - excess]
                self.used_tokens -= excess
                self.evicted_tokens += excess
                break
            parent = leaf.parent
            del parent.children[leaf.key[0]]
            self.used_tokens -= len(leaf.key)
            self.evicted_tokens += len(leaf.key)
            if parent is not self.root and not parent.children and parent.ref_count == 0:
                heapq.heappush(heap, (parent.h, next(_tick), parent))

    def _leaves(self):
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            if node.children:
                stack.extend(node.children.values())
            else:
                yield node


def _common_len(key: tuple[int, ...], tokens: Sequence[int], start: int) -> int:
    n = 0
    limit = min(len(key), len(tokens) - start)
    while n < limit and key[n] == tokens[start + n]:
        n += 1
    return n


def _prompt(request: Request) -> tuple[int, ...]:
    if request.prompt_tokens is None:
        raise ValueError("RadixCache needs requests with prompt_tokens (see session_workload)")
    return tuple(request.prompt_tokens)
