"""Block-hash-chained prefix cache (vLLM automatic prefix caching style).

The KV cache is split into fixed-size blocks. Block ``k`` of a prompt is
identified by ``H_k = hash(H_{k-1}, tokens_k)``, so equal hashes imply equal
prefixes and a lookup is one dict probe per block. Compared with a radix tree
it is simpler and allocator-friendly, but it only hits on whole blocks: a
shared prefix of 30 tokens with 16-token blocks reuses just 16.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

from ..workload import Request


def chain_hashes(tokens: Sequence[int], block_size: int) -> list[int]:
    """Chained hashes of every full block of ``tokens``."""
    hashes, parent = [], None
    for start in range(0, len(tokens) - block_size + 1, block_size):
        parent = hash((parent, tuple(tokens[start : start + block_size])))
        hashes.append(parent)
    return hashes


class BlockHashCache:
    def __init__(self, capacity_tokens: int, block_size: int = 16):
        if capacity_tokens < 0 or block_size < 1:
            raise ValueError("capacity_tokens must be >= 0 and block_size >= 1")
        self.block_size = block_size
        self.capacity_blocks = capacity_tokens // block_size
        # block hash -> ref count; order is LRU (front evicted first).
        self._blocks: OrderedDict[int, int] = OrderedDict()
        self._held: dict[int, list[int]] = {}  # request id -> pinned hashes
        self.evicted_blocks = 0

    @property
    def used_tokens(self) -> int:
        return len(self._blocks) * self.block_size

    def match_prefix(self, tokens: Sequence[int]) -> int:
        matched = 0
        for h in chain_hashes(tokens, self.block_size):
            if h not in self._blocks:
                break
            matched += 1
        return matched * self.block_size

    def insert_tokens(self, tokens: Sequence[int]) -> list[int]:
        """Cache every full block that fits; return the hashes now cached."""
        cached = []
        for h in chain_hashes(tokens, self.block_size):
            if h not in self._blocks:
                if not self._make_room():
                    break
                self._blocks[h] = 0
            # Pin while inserting so making room for a deeper block cannot
            # evict this chain's own earlier blocks.
            self._blocks[h] += 1
            cached.append(h)
        for h in cached:
            self._blocks[h] -= 1
        # Touch deepest blocks first so a chain's tail is evicted before its root.
        for h in reversed(cached):
            self._blocks.move_to_end(h)
        return cached

    # --------------------------------------------------- simulator protocol
    def lookup(self, request: Request, now: float) -> int:
        return self.match_prefix(_prompt(request))

    def insert(self, request: Request, now: float) -> None:
        hashes = self.insert_tokens(_prompt(request))
        for h in hashes:
            self._blocks[h] += 1
        self._held[request.id] = hashes

    def release(self, request: Request, now: float) -> None:
        for h in self._held.pop(request.id, []):
            if h in self._blocks:
                self._blocks[h] -= 1
        if request.output_tokens is not None:
            self.insert_tokens(_prompt(request) + tuple(request.output_tokens))

    def _make_room(self) -> bool:
        if len(self._blocks) < self.capacity_blocks:
            return True
        for h, refs in self._blocks.items():
            if refs == 0:
                del self._blocks[h]
                self.evicted_blocks += 1
                return True
        return False


def _prompt(request: Request) -> tuple[int, ...]:
    if request.prompt_tokens is None:
        raise ValueError("BlockHashCache needs requests with prompt_tokens")
    return tuple(request.prompt_tokens)
