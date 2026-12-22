"""Gateway cache sharing across tenants: isolation vs reuse, LRU vs fair share.

Three "quiet" tenants each ask a Zipf-skewed mix of questions: half from a
common pool every tenant asks (product FAQ), half from their own private
pool. A "noisy" tenant floods the gateway with one-off prompts that never
repeat, at twice the quiet tenants' combined volume. The response cache is
far smaller than the total working set.

Grid: cache scope (shared vs per-tenant) x eviction (global LRU vs
fair share by owner). Reported: quiet-tenant hit rate, noisy hit rate,
backend calls, and how many entries the noisy tenant holds at the end.

Usage: python benchmarks/gateway_cache_share.py   (about 50 s)
"""

from __future__ import annotations

import random

from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.response_cache import ResponseCache
from posteriorcache.gateway.tenants import TenantLimiter

QUIET = ("alpha", "beta", "gamma")
PER_QUIET = 500
COMMON, PRIVATE = 50, 50
NOISY = 2 * PER_QUIET * len(QUIET)
CACHE_ENTRIES = 134
ZIPF_S = 1.1


def zipf_sampler(rng: random.Random, n: int):
    weights = [1 / (i + 1) ** ZIPF_S for i in range(n)]
    return lambda: rng.choices(range(n), weights)[0]


def workload(seed: int = 0) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    common, private = zipf_sampler(rng, COMMON), zipf_sampler(rng, PRIVATE)
    reqs = []
    for t in QUIET:
        for _ in range(PER_QUIET):
            prompt = f"faq {common()}" if rng.random() < 0.5 else f"{t} doc {private()}"
            reqs.append((t, prompt))
    reqs += [("noisy", f"one-off {i}") for i in range(NOISY)]
    rng.shuffle(reqs)
    return reqs


def run(scope: str, fair: bool, reqs: list[tuple[str, str]]) -> dict:
    cache = ResponseCache(max_entries=CACHE_ENTRIES, fair_share=fair)
    app = create_app(MockBackend(time_scale=0), cache, tenants=TenantLimiter(), cache_scope=scope)
    client = TestClient(app)
    hits = {"quiet": [0, 0], "noisy": [0, 0]}
    for tenant, prompt in reqs:
        r = client.post(
            "/v1/chat/completions",
            json={"model": "m", "temperature": 0, "max_tokens": 16,
                  "messages": [{"role": "user", "content": prompt}]},
            headers={"X-PosteriorCache-Tenant": tenant},
        )
        group = hits["noisy" if tenant == "noisy" else "quiet"]
        group[0] += r.headers["x-posteriorcache"] == "hit"
        group[1] += 1
    stats = client.get("/stats").json()
    return {
        "quiet_hit": hits["quiet"][0] / hits["quiet"][1],
        "noisy_hit": hits["noisy"][0] / hits["noisy"][1],
        "backend_calls": stats["gateway"]["backend_calls"],
        "noisy_entries": stats["cache"]["owners"].get("noisy", 0),
    }


def main() -> None:
    reqs = workload()
    print(f"{len(reqs)} requests, cache {CACHE_ENTRIES} entries\n")
    print("| scope | eviction | quiet hit rate | noisy hit rate | backend calls | noisy entries at end |")
    print("|---|---|---|---|---|---|")
    for scope in ("shared", "tenant"):
        for fair in (False, True):
            r = run(scope, fair, reqs)
            print(
                f"| {scope} | {'fair share' if fair else 'global LRU'} | {r['quiet_hit']:.1%} "
                f"| {r['noisy_hit']:.1%} | {r['backend_calls']} | {r['noisy_entries']} |"
            )


if __name__ == "__main__":
    main()
