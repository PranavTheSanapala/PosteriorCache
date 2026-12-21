"""How far a daily dollar cap goes when cache answers are free.

One tenant with a $0.02/day cap sends chat requests through the gateway
(mock backend, gpt-4o-style prices) at several repeat rates. The script counts
how many requests were answered before the cap started refusing backend-bound
work (repeats draw from the 50 most recent answered questions), and what the ledger says was billed and saved.

    python benchmarks/spend_cap.py
"""

from __future__ import annotations

import argparse
import random

from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.ledger import SpendLedger
from posteriorcache.gateway.tenants import TenantLimiter


def run(repeat: float, requests: int, cap: float, seed: int) -> dict:
    rng = random.Random(seed)
    ledger = SpendLedger(prices={"gpt-4o": (2.5, 10.0)}, default_cap=cap)
    app = create_app(MockBackend(time_scale=0), tenants=TenantLimiter(api_keys={"sk": "team"}), ledger=ledger)
    client = TestClient(app)
    asked: list[str] = []
    answered = refused = 0
    for i in range(requests):
        if asked and rng.random() < repeat:
            text = rng.choice(asked[-50:])
        else:
            text = f"question {i}: " + "context " * rng.randint(100, 400)
        r = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "max_tokens": 128, "temperature": 0,
                  "messages": [{"role": "user", "content": text}]},
            headers={"Authorization": "Bearer sk"},
        )
        if r.status_code == 200:
            answered += 1
            if text not in asked[-50:]:
                asked.append(text)  # answered questions become repeat candidates
        else:
            refused += 1
    tot = ledger.query(tenant="team", group_by=())["totals"]
    return {"repeat": repeat, "answered": answered, "refused": refused,
            "billed": tot["billed_dollars"], "saved": tot["saved_dollars"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--requests", type=int, default=300)
    p.add_argument("--cap", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print(f"cap ${args.cap}/day, {args.requests} requests\n")
    print("| repeat rate | answered | refused (429 spend_cap) | billed $ | saved $ |")
    print("|---:|---:|---:|---:|---:|")
    for repeat in (0.0, 0.4, 0.7, 0.9):
        r = run(repeat, args.requests, args.cap, args.seed)
        print(f"| {repeat:.0%} | {r['answered']} | {r['refused']} | {r['billed']:.4f} | {r['saved']:.4f} |")


if __name__ == "__main__":
    main()
