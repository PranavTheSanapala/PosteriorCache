"""Gateway multi-tenant test: noisy neighbour isolation and cache-free budgets.

Scenario A (isolation): one backend with a few FIFO slots serves two tenants.
"quiet" sends at 40% of capacity; "noisy" floods at 1.5x capacity. Without
limits the backend queue is shared, so the quiet tenant's latency follows the
noisy one's. With a per-tenant request rate limit (half the capacity each),
the flood is refused at the door with 429s and the quiet tenant keeps its
latency.

Scenario B (budgets): one tenant with a fixed tokens-per-minute budget sends
the same number of requests twice, once with all-unique prompts and once with
70% repeats. Only backend tokens are charged, so repeat-heavy traffic gets
far more answers out of the same budget.

Usage: python benchmarks/gateway_tenants.py
"""

from __future__ import annotations

import asyncio
import random
import statistics
import time

import httpx

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.tenants import TenantLimiter

SLOTS = 4
TIME_SCALE = 0.05
DURATION_S = 4.0  # wall-clock seconds of offered traffic in scenario A
PROMPT_CHARS, MAX_TOKENS = 800, 64


class SlottedBackend(MockBackend):
    """MockBackend that serves at most ``slots`` requests at once, FIFO."""

    def __init__(self, slots: int, **kw):
        super().__init__(**kw)
        self.slots = asyncio.Semaphore(slots)

    async def complete(self, body):
        async with self.slots:
            return await super().complete(body)


def capacity_rps() -> float:
    cost = MockBackend().cost
    n = PROMPT_CHARS // 4
    service = cost.prefill_time(n) + MAX_TOKENS * cost.decode_step_time(1, n)
    return SLOTS / (service * TIME_SCALE)


def body(text: str) -> dict:
    return {
        "model": "m",
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": text + " " + "x" * PROMPT_CHARS}],
    }


def arrivals(rate: float, duration: float, rng: random.Random) -> list[float]:
    t, out = 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t > duration:
            return out
        out.append(t)


async def drive(app, schedule) -> list[tuple[str, int, float]]:
    """schedule: (at, tenant, prompt); returns (tenant, status, latency)."""
    results = []

    async def send(client, at, tenant, prompt):
        await asyncio.sleep(max(0.0, at - (time.perf_counter() - t0)))
        start = time.perf_counter()
        r = await client.post(
            "/v1/chat/completions", json=body(prompt), headers={"X-PosteriorCache-Tenant": tenant}
        )
        results.append((tenant, r.status_code, time.perf_counter() - start))

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw", timeout=None) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(send(client, *s) for s in schedule))
    return results


def scenario_a() -> list[dict]:
    cap = capacity_rps()
    rng = random.Random(0)
    schedule = [(t, "quiet", f"q{i}") for i, t in enumerate(arrivals(0.4 * cap, DURATION_S, rng))]
    schedule += [(t, "noisy", f"n{i}") for i, t in enumerate(arrivals(1.5 * cap, DURATION_S, rng))]
    rows = []
    for label, limiter in (
        ("no limits", None),
        ("per-tenant rps", TenantLimiter(rps=0.5 * cap, burst=0.1 * cap)),
    ):
        app = create_app(SlottedBackend(SLOTS, time_scale=TIME_SCALE), tenants=limiter)
        res = asyncio.run(drive(app, schedule))
        row = {"policy": label}
        for tenant in ("quiet", "noisy"):
            mine = [r for r in res if r[0] == tenant]
            ok = sorted(r[2] for r in mine if r[1] == 200)
            row[tenant] = {
                "sent": len(mine),
                "ok": len(ok) / len(mine),
                "p50_ms": 1000 * statistics.median(ok) if ok else float("nan"),
                "p99_ms": 1000 * ok[min(len(ok) - 1, int(0.99 * len(ok)))] if ok else float("nan"),
            }
        rows.append(row)
    return rows


def scenario_b(n: int = 200, repeat_share: float = 0.7) -> list[dict]:
    rows = []
    for label, share in (("unique prompts", 0.0), (f"{repeat_share:.0%} repeats", repeat_share)):
        rng = random.Random(1)
        prompts = []
        for i in range(n):
            if prompts and rng.random() < share:
                prompts.append(rng.choice(prompts[:20] or prompts))
            else:
                prompts.append(f"p{i}")
        # budget: what 40 unique requests cost
        probe = asyncio.run(MockBackend(time_scale=0).complete(body("probe")))
        tpm = 40 * probe["usage"]["total_tokens"]
        limiter = TenantLimiter(tokens_per_minute=tpm)
        app = create_app(MockBackend(time_scale=0), tenants=limiter)
        res = asyncio.run(drive(app, [(0.0005 * i, "t", p) for i, p in enumerate(prompts)]))
        stats = limiter.stats()["t"]
        rows.append(
            {
                "traffic": label,
                "answered": sum(1 for r in res if r[1] == 200),
                "throttled": sum(1 for r in res if r[1] == 429),
                "backend_tokens": stats["backend_tokens"],
                "cache_tokens": stats["saved_tokens"],
            }
        )
    return rows


def main() -> None:
    print(f"Scenario A: {SLOTS}-slot backend, capacity {capacity_rps():.0f} req/s (wall clock)\n")
    print("| policy | tenant | sent | served | p50 latency | p99 latency |")
    print("| --- | --- | --- | --- | --- | --- |")
    for row in scenario_a():
        for tenant in ("quiet", "noisy"):
            r = row[tenant]
            print(
                f"| {row['policy']} | {tenant} | {r['sent']} | {r['ok']:.0%} "
                f"| {r['p50_ms']:.0f} ms | {r['p99_ms']:.0f} ms |"
            )
    print("\nScenario B: 200 requests, token budget = cost of 40 unique requests\n")
    print("| traffic | answered | throttled | backend tokens | tokens served from cache |")
    print("| --- | --- | --- | --- | --- |")
    for r in scenario_b():
        print(
            f"| {r['traffic']} | {r['answered']} | {r['throttled']} "
            f"| {r['backend_tokens']} | {r['cache_tokens']} |"
        )


if __name__ == "__main__":
    main()
