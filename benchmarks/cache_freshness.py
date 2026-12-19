"""Per-request freshness vs. one global TTL.

Two kinds of callers share one gateway: most are happy with any cached answer
up to an hour old (FAQ bots), but a fraction need answers at most 30 s old
(prices, live tool results). Without per-request control the operator must
pick one TTL for everyone: a long one serves stale answers to the sensitive
callers, a short one throws away most hits. With ``Cache-Control: max-age=30``
on the sensitive requests, both get what they need from one cache.

The stream is an hour of Poisson arrivals over Zipf-skewed deterministic
prompts on a virtual clock, replayed through the gateway's own cache path
(``parse_cache_control`` + ``ResponseCache.lookup``/``put``), so it runs in
about a second. A *violation* is a sensitive caller served an answer older
than 30 s.

Usage: python benchmarks/cache_freshness.py [--seed 0]
"""

from __future__ import annotations

import argparse
import random

from posteriorcache.gateway.cache_control import parse_cache_control
from posteriorcache.gateway.response_cache import ResponseCache

DURATION_S = 3600.0
RATE = 5.0  # requests per second
PROMPTS = 2000
ZIPF_S = 1.1
SENSITIVE_SHARE = 0.2
FRESH_S = 30.0


class Clock:
    t = 0.0

    def __call__(self) -> float:
        return self.t


def workload(seed: int) -> list[tuple[float, int, bool]]:
    rng = random.Random(seed)
    weights = [1 / (i + 1) ** ZIPF_S for i in range(PROMPTS)]
    t, out = 0.0, []
    while True:
        t += rng.expovariate(RATE)
        if t > DURATION_S:
            return out
        prompt = rng.choices(range(PROMPTS), weights)[0]
        out.append((t, prompt, rng.random() < SENSITIVE_SHARE))


def run(requests, ttl_s: float, directives: bool) -> dict[str, float]:
    clock = Clock()
    cache = ResponseCache(ttl_s=ttl_s, clock=clock)
    hits = calls = violations = sensitive = 0
    for t, prompt, is_sensitive in requests:
        clock.t = t
        headers = {"cache-control": f"max-age={FRESH_S:g}"} if directives and is_sensitive else {}
        cc = parse_cache_control(headers)
        found = cache.lookup(str(prompt), max_age=cc.max_age) if cc.lookup else None
        sensitive += is_sensitive
        if found is None:
            calls += 1
            cache.put(str(prompt), {"at": t}, ttl=cc.ttl)
            continue
        hits += 1
        if is_sensitive and found[1] > FRESH_S:
            violations += 1
    n = len(requests)
    return {
        "hit_rate": hits / n,
        "backend_calls": calls,
        "violations": violations,
        "violation_rate": violations / sensitive,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    requests = workload(args.seed)
    policies = [
        ("global TTL 3600 s", 3600.0, False),
        ("global TTL 30 s", 30.0, False),
        ("TTL 3600 s + max-age=30 on sensitive", 3600.0, True),
    ]
    print(f"{len(requests)} requests, {SENSITIVE_SHARE:.0%} need answers <= {FRESH_S:g} s old\n")
    print("| Policy | Hit rate | Backend calls | Stale answers to sensitive callers |")
    print("| --- | ---: | ---: | ---: |")
    for name, ttl, directives in policies:
        r = run(requests, ttl, directives)
        print(
            f"| {name} | {r['hit_rate']:.1%} | {r['backend_calls']:,} | "
            f"{r['violations']:,} ({r['violation_rate']:.1%}) |"
        )


if __name__ == "__main__":
    main()
