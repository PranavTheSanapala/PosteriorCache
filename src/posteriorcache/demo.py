"""A 30-second guided demo of the gateway.

``posteriorcache-demo`` sends a small, realistic chat workload (a support bot:
a shared system prompt, a handful of popular questions asked over and over,
some paraphrased, some one-off questions, a few streamed) through the gateway
and prints what the caches did: how many requests never reached the model,
the latency of each outcome, and the tokens and dollars saved.

With ``--url`` it drives a running gateway (for example the docker-compose
stack in ``examples/``); without it, it builds one in-process in front of the
mock backend, so it needs no GPU, no server and no network.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import httpx

from .entrypoints import add_version_flag

SYSTEM_PROMPT = (
    "You are the support assistant for Acme Cloud. Answer briefly and accurately, "
    "and link to the docs when it helps."
)

FAQ = [
    "How do I reset my password?",
    "What regions do you support?",
    "How is storage billed?",
    "Can I get a refund for unused credits?",
    "How do I rotate my API key?",
    "What is the rate limit on the free tier?",
    "How do I export my data?",
    "Do you support single sign-on?",
    "How do I delete my account?",
    "Why was my card declined?",
    "How do I invite a teammate?",
    "What happens when my trial ends?",
]

# Rewordings a user might type; the semantic cache should catch these.
PARAPHRASES = {
    "How do I reset my password?": "how do i reset my password",
    "What regions do you support?": "What regions do you support??",
    "How do I rotate my API key?": "how do I rotate my api key?",
    "How do I export my data?": "How do I export my data please?",
}


@dataclass
class DemoRequest:
    body: dict[str, Any]
    kind: str  # "faq", "paraphrase" or "unique"


def demo_workload(
    n: int = 200,
    seed: int = 0,
    unique_frac: float = 0.15,
    paraphrase_frac: float = 0.1,
    stream_frac: float = 0.1,
    zipf_s: float = 1.1,
) -> list[DemoRequest]:
    """Support-bot traffic: Zipf-popular FAQ questions, some paraphrased, some
    one-off questions nobody asks twice, and a share of streamed requests."""
    rng = random.Random(seed)
    weights = [1.0 / (i + 1) ** zipf_s for i in range(len(FAQ))]
    out: list[DemoRequest] = []
    for i in range(n):
        u = rng.random()
        if u < unique_frac:
            text, kind = f"My order #{100000 + i} shows status {rng.randint(1, 9)}, why?", "unique"
        else:
            text = rng.choices(FAQ, weights)[0]
            kind = "faq"
            if u < unique_frac + paraphrase_frac and text in PARAPHRASES:
                text, kind = PARAPHRASES[text], "paraphrase"
        body: dict[str, Any] = {
            "model": "demo",
            "temperature": 0,
            "max_tokens": 64,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        }
        if rng.random() < stream_frac:
            body["stream"] = True
        out.append(DemoRequest(body, kind))
    return out


@dataclass
class DemoResult:
    requests: int = 0
    errors: int = 0
    wall_s: float = 0.0
    outcomes: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    latency_s: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def backend_calls(self) -> int:
        return int(self.stats.get("gateway", {}).get("backend_calls", 0))

    @property
    def avoided_frac(self) -> float:
        return 1.0 - self.backend_calls / self.requests if self.requests else 0.0


def run_demo(
    client: httpx.Client, workload: list[DemoRequest], api_key: str | None = None
) -> DemoResult:
    """Send ``workload`` one request at a time through ``client`` (an
    ``httpx.Client`` with the gateway as base URL, or a FastAPI TestClient)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    res = DemoResult()
    start = time.perf_counter()
    for req in workload:
        t0 = time.perf_counter()
        if req.body.get("stream"):
            with client.stream(
                "POST", "/v1/chat/completions", json=req.body, headers=headers
            ) as r:
                for _ in r.iter_lines():
                    pass
        else:
            r = client.post("/v1/chat/completions", json=req.body, headers=headers)
        dt = time.perf_counter() - t0
        res.requests += 1
        if r.status_code != 200:
            res.errors += 1
        outcome = r.headers.get("x-posteriorcache", "unknown")
        res.outcomes[outcome] += 1
        res.latency_s[outcome].append(dt)
    res.wall_s = time.perf_counter() - start
    res.stats = client.get("/stats", headers=headers).json()
    return res


def format_report(res: DemoResult) -> str:
    g = res.stats.get("gateway", {})
    lines = [
        f"Sent {res.requests} chat requests in {res.wall_s:.1f} s "
        f"({res.errors} errors).",
        "",
        "| outcome | requests | share | p50 latency |",
        "|---|---:|---:|---:|",
    ]
    for outcome, n in sorted(res.outcomes.items(), key=lambda kv: -kv[1]):
        p50 = statistics.median(res.latency_s[outcome]) * 1000
        lines.append(f"| {outcome} | {n} | {n / res.requests:.0%} | {p50:.1f} ms |")
    lines += [
        "",
        f"Backend calls: {res.backend_calls} of {res.requests} "
        f"({res.avoided_frac:.0%} of requests never reached the model).",
        f"Tokens saved: {g.get('saved_tokens', 0):,}; "
        f"dollars saved: ${g.get('saved_dollars', 0.0):.4f}.",
    ]
    miss = res.latency_s.get("miss")
    hit = res.latency_s.get("hit")
    if miss and hit:
        speedup = statistics.median(miss) / max(statistics.median(hit), 1e-9)
        lines.append(f"A cache hit answers {speedup:.0f}x faster than a miss (p50).")
    return "\n".join(lines)


def local_client(time_scale: float = 0.05, price_per_mtok: float = 0.60):
    """An in-process gateway in front of the mock backend, configured like
    ``examples/gateway.toml`` (posterior admission + semantic cache)."""
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app
    from posteriorcache.gateway.backends import MockBackend
    from posteriorcache.gateway.response_cache import ResponseCache
    from posteriorcache.gateway.semantic import SemanticCache

    app = create_app(
        MockBackend(time_scale=time_scale),
        cache=ResponseCache(admission_threshold=0.3),
        semantic=SemanticCache(threshold=0.9),
        dollars_per_mtok=price_per_mtok,
    )
    return TestClient(app)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="posteriorcache-demo",
        description="Send a support-bot workload through the gateway and show what it saved.",
    )
    add_version_flag(p)
    p.add_argument("--url", help="running gateway base URL (default: in-process mock gateway)")
    p.add_argument("--api-key", help="API key, if the gateway requires one")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--time-scale",
        type=float,
        default=0.05,
        help="mock backend latency scale for the in-process gateway",
    )
    p.add_argument("--json", action="store_true", help="print the raw /stats JSON too")
    args = p.parse_args(argv)

    workload = demo_workload(args.requests, seed=args.seed)
    if args.url:
        client = httpx.Client(base_url=args.url.rstrip("/"), timeout=60.0)
    else:
        client = local_client(time_scale=args.time_scale)
    with client:
        res = run_demo(client, workload, api_key=args.api_key)
    print(format_report(res))
    if args.json:
        print(json.dumps(res.stats, indent=2))


if __name__ == "__main__":
    main()
