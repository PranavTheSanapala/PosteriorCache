"""Prefill/decode disaggregation vs. colocated replicas on the same GPU budget.

Colocated engines run prefill and decode in the same forward passes, so a long
prompt's prefill stalls every running sequence's next token (prefill-decode
interference). Disaggregated serving (DistServe, Splitwise, Mooncake) puts
prefill and decode on separate GPU pools: a prefill instance computes the
prompt and the first token, ships the KV cache over the network, and a decode
instance continues generation without ever being interrupted by prefill.

The price is the KV transfer (prompt_len * kv_bytes_per_token over the link)
and the fact that each pool must be sized for its own load: too few prefill
GPUs and TTFT explodes, too few decode GPUs and TPOT does.

This module models both layouts with the same :class:`CostModel` so they can
be compared on TTFT, TPOT, goodput and $/token for a fixed GPU count.
"""

from __future__ import annotations

import copy
import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .costmodel import CostModel, attn_pairs
from .metrics import percentile, slo_attainment
from .schedulers import ContinuousBatcher, Scheduler
from .simulator import EngineStats, simulate
from .workload import Request


@dataclass(frozen=True)
class KVTransfer:
    """Network link between prefill and decode instances.

    Defaults: fp16 KV for a 7B model (2 * 32 layers * 4096 dims * 2 bytes =
    0.5 MB/token) over a 200 Gb/s InfiniBand NIC (~25 GB/s).
    """

    kv_bytes_per_token: float = 2 * 32 * 4096 * 2
    bandwidth_gb_s: float = 25.0
    latency_s: float = 0.0005

    def seconds(self, tokens: int) -> float:
        return self.latency_s + tokens * self.kv_bytes_per_token / (
            self.bandwidth_gb_s * 1e9
        )


@dataclass
class ClusterResult:
    """Cluster-level outcome of one layout."""

    layout: str
    gpus: int
    requests: list[Request]
    busy_s: float
    ttft_p50_s: float
    ttft_p99_s: float
    tpot_p50_s: float
    tpot_p99_s: float
    throughput_tok_s: float
    dollars_per_million_tokens: float
    utilization: float

    def goodput(self, ttft_slo_s: float, tpot_slo_s: float | None = None) -> float:
        """Requests/s meeting both SLOs (DistServe's goodput)."""
        done = [r for r in self.requests if r.finish_time is not None]
        span = max(r.finish_time for r in done) - min(r.arrival_time for r in done)
        rate = len(self.requests) / span if span > 0 else math.inf
        return rate * slo_attainment(self.requests, ttft_slo_s, tpot_slo_s)


def _result(
    layout: str, gpus: int, reqs: list[Request], busy_s: float, cost: CostModel
) -> ClusterResult:
    done = [r for r in reqs if r.finish_time is not None]
    if not done:
        raise ValueError("no completed requests")
    span = max(r.finish_time for r in done) - min(r.arrival_time for r in done)
    out = sum(r.output_len for r in done)
    ttft = [r.first_token_time - r.arrival_time for r in done]
    tpot = [
        (r.finish_time - r.first_token_time) / (r.output_len - 1)
        for r in done
        if r.output_len > 1
    ]
    return ClusterResult(
        layout=layout,
        gpus=gpus,
        requests=reqs,
        busy_s=busy_s,
        ttft_p50_s=percentile(ttft, 50),
        ttft_p99_s=percentile(ttft, 99),
        tpot_p50_s=percentile(tpot, 50) if tpot else 0.0,
        tpot_p99_s=percentile(tpot, 99) if tpot else 0.0,
        throughput_tok_s=out / span if span > 0 else math.inf,
        dollars_per_million_tokens=gpus * cost.dollars(span) / out * 1e6,
        utilization=busy_s / (gpus * span) if span > 0 else math.nan,
    )


def simulate_colocated(
    requests: Sequence[Request],
    replicas: int,
    cost: CostModel | None = None,
    make_scheduler: Callable[[], Scheduler] = ContinuousBatcher,
) -> ClusterResult:
    """``replicas`` identical engines, requests dispatched round-robin."""
    if replicas < 1:
        raise ValueError("need at least one replica")
    cost = cost or CostModel()
    ordered = sorted(requests, key=lambda r: r.arrival_time)
    out: list[Request] = []
    busy = 0.0
    for k in range(replicas):
        stats = EngineStats()
        out += simulate(ordered[k::replicas], make_scheduler(), cost, stats=stats)
        busy += stats.busy_s
    out.sort(key=lambda r: r.id)
    return _result(f"colocated x{replicas}", replicas, out, busy, cost)


def _prefill_pool(
    reqs: list[Request], instances: int, cost: CostModel, max_prefill_tokens: int
) -> float:
    """Batch prompts onto the earliest-free prefill instance; sets first_token_time."""
    free = [(0.0, k) for k in range(instances)]
    heapq.heapify(free)
    busy = 0.0
    i = 0
    while i < len(reqs):
        f, k = heapq.heappop(free)
        start = max(f, reqs[i].arrival_time)
        batch = [reqs[i]]
        tokens = reqs[i].prompt_len
        i += 1
        while (
            i < len(reqs)
            and reqs[i].arrival_time <= start
            and tokens + reqs[i].prompt_len <= max_prefill_tokens
        ):
            batch.append(reqs[i])
            tokens += reqs[i].prompt_len
            i += 1
        dt = cost.prefill_time(tokens, sum(attn_pairs(0, r.prompt_len) for r in batch))
        busy += dt
        for r in batch:
            r.start_time = start
            r.first_token_time = start + dt
            r.generated = 1
            r.last_token_time = start + dt
            if r.done:
                r.finish_time = start + dt
        heapq.heappush(free, (start + dt, k))
    return busy


def _decode_instance(
    items: list[tuple[float, Request]], cost: CostModel, max_batch: int
) -> float:
    """Decode-only continuous batching; ``items`` are (KV ready time, request)."""
    items.sort(key=lambda x: (x[0], x[1].id))
    running: list[Request] = []
    t = 0.0
    busy = 0.0
    i = 0
    while i < len(items) or running:
        while i < len(items) and items[i][0] <= t and len(running) < max_batch:
            running.append(items[i][1])
            i += 1
        if not running:
            t = items[i][0]
            continue
        kv = sum(r.prompt_len + r.generated for r in running)
        dt = cost.decode_step_time(len(running), kv)
        t += dt
        busy += dt
        for r in running:
            r.generated += 1
            r.max_itl = max(r.max_itl, t - r.last_token_time)
            r.last_token_time = t
            if r.done:
                r.finish_time = t
        running = [r for r in running if not r.done]
    return busy


def simulate_disaggregated(
    requests: Sequence[Request],
    prefill_instances: int,
    decode_instances: int,
    cost: CostModel | None = None,
    transfer: KVTransfer | None = None,
    max_prefill_tokens: int = 4096,
    max_batch: int = 64,
) -> ClusterResult:
    """Separate prefill and decode pools joined by a KV-cache transfer.

    Prefill instances batch waiting prompts up to ``max_prefill_tokens`` and
    emit the first token. Each request's KV then crosses the link
    (:class:`KVTransfer`) and goes to the decode instance with the fewest
    output tokens assigned so far, which decodes without prefill interruptions.
    """
    if prefill_instances < 1 or decode_instances < 1:
        raise ValueError("need at least one prefill and one decode instance")
    cost = cost or CostModel()
    transfer = transfer or KVTransfer()
    reqs = sorted((copy.copy(r) for r in requests), key=lambda r: r.arrival_time)
    busy = _prefill_pool(reqs, prefill_instances, cost, max_prefill_tokens)

    pending = sorted(
        (
            (r.first_token_time + transfer.seconds(r.prompt_len), r)
            for r in reqs
            if not r.done
        ),
        key=lambda x: (x[0], x[1].id),
    )
    assigned: list[list[tuple[float, Request]]] = [[] for _ in range(decode_instances)]
    load = [0] * decode_instances  # output tokens still owed, a proxy for batch size
    for ready, r in pending:
        k = min(range(decode_instances), key=lambda j: load[j])
        assigned[k].append((ready, r))
        load[k] += r.output_len
    for items in assigned:
        busy += _decode_instance(items, cost, max_batch)

    reqs.sort(key=lambda r: r.id)
    return _result(
        f"disagg {prefill_instances}P+{decode_instances}D",
        prefill_instances + decode_instances,
        reqs,
        busy,
        cost,
    )
