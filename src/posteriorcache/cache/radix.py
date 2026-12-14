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
from typing import Sequence

from ..workload import Request

_tick = itertools.count()


class _Node:
    __slots__ = ("key", "children", "parent", "last_access", "ref_count")

    def __init__(self, key: tuple[int, ...], parent: _Node | None, now: float):
        self.key = key
        self.children: dict[int, _Node] = {}
        self.parent = parent
        self.last_access = now
        self.ref_count = 0


class RadixCache:
    """Token-level prefix cache with a capacity measured in tokens."""

    def __init__(self, capacity_tokens: int, partial_eviction: bool = True):
        """
        Args:
            capacity_tokens: KV capacity in tokens.
            partial_eviction: trim only as many tokens as needed from the tail
                of the least recently used leaf, instead of dropping the whole
                leaf (often an entire conversation branch).
        """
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
            matched += n
            if now is not None:
                child.last_access = now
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
            child.last_access = now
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
            leaf = _Node(remainder, node, now)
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
        upper = _Node(child.key[:n], parent, child.last_access)
        upper.ref_count = child.ref_count
        parent.children[upper.key[0]] = upper
        child.key = child.key[n:]
        child.parent = upper
        upper.children[child.key[0]] = child
        return upper

    def _lock(self, node: _Node, delta: int) -> None:
        while node is not None and node is not self.root:
            node.ref_count += delta
            node = node.parent

    def _evict(self, needed: int) -> None:
        if self.used_tokens + needed <= self.capacity_tokens:
            return
        heap = [(n.last_access, next(_tick), n) for n in self._leaves() if n.ref_count == 0]
        heapq.heapify(heap)
        while heap and self.used_tokens + needed > self.capacity_tokens:
            _, _, leaf = heapq.heappop(heap)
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
                heapq.heappush(heap, (parent.last_access, next(_tick), parent))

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
