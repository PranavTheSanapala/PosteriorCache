"""Two-tier KV cache: a small GPU (HBM) tier backed by a large CPU (DRAM) tier.

GPU memory holds only a few hundred thousand tokens of KV, but host DRAM can
hold millions. Systems like LMCache and Mooncake keep evicted prefixes in
DRAM and copy them back over PCIe on a hit, which is several times cheaper
than recomputing them: about 0.5 MB of KV per token for a 7B model at
~25 GB/s is ~20 us per token, versus ~100 us to recompute it.

This cache writes every prefix through to both tiers. On lookup, tokens found
only in the CPU tier are promoted to the GPU tier, and the copy time is
reported through :meth:`load_seconds` so the simulator charges it.
"""

from __future__ import annotations

from ..workload import Request


class TwoTierCache:
    def __init__(self, gpu, cpu, load_s_per_token: float = 2e-5):
        self.gpu = gpu
        self.cpu = cpu
        self.load_s_per_token = load_s_per_token
        self._loads: dict[int, int] = {}
        self.gpu_hit_tokens = 0
        self.cpu_hit_tokens = 0

    def lookup(self, request: Request, now: float) -> int:
        on_gpu = self.gpu.lookup(request, now)
        on_cpu = self.cpu.lookup(request, now)
        self.gpu_hit_tokens += on_gpu
        if on_cpu > on_gpu:
            self._loads[request.id] = on_cpu - on_gpu
            self.cpu_hit_tokens += on_cpu - on_gpu
            return on_cpu
        self._loads.pop(request.id, None)
        return on_gpu

    def load_seconds(self, request: Request) -> float:
        """PCIe copy time for the tokens the last lookup found only in DRAM."""
        return self._loads.pop(request.id, 0) * self.load_s_per_token

    def insert(self, request: Request, now: float) -> None:
        self.gpu.insert(request, now)  # also promotes CPU-tier hits
        self.cpu.insert(request, now)

    def release(self, request: Request, now: float) -> None:
        for tier in (self.gpu, self.cpu):
            release = getattr(tier, "release", None)
            if release is not None:
                release(request, now)
