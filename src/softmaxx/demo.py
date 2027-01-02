"""A 30-second guided demo of the gateway.

``softmaxx-demo`` sends a small, realistic chat workload (a support bot:
a shared system prompt, a handful of popular questions asked over and over,
some paraphrased, some one-off questions, a few streamed) through the gateway
and prints what the caches did: how many requests never reached the model,
the latency of each outcome, and the tokens and dollars saved.

With ``--url`` it drives a running gateway (for example the docker-compose
stack in ``examples/``); without it, it starts one on a free local port in front
of the mock backend, so it needs no GPU, no model server and no internet.
"""

from __future__ import annotations

import argparse
import json
import random
import socket
import statistics
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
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


ANSWERED_WITHOUT_MODEL = ("hit", "semantic", "coalesced")


@dataclass
class DemoResult:
    requests: int = 0
    errors: int = 0
    wall_s: float = 0.0
    outcomes: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    latency_s: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    stats: dict[str, Any] = field(default_factory=dict)
    stats_before: dict[str, Any] = field(default_factory=dict)
    first_error: str = ""

    @property
    def answered(self) -> int:
        return self.requests - self.errors

    @property
    def avoided(self) -> int:
        """Requests answered without the model, by what each reply's header said.
        Not from ``/stats``: an ordinary key may not read it, and on a shared
        gateway it counts everybody's traffic."""
        return sum(self.outcomes.get(o, 0) for o in ANSWERED_WITHOUT_MODEL)

    @property
    def avoided_frac(self) -> float:
        return self.avoided / self.answered if self.answered else 0.0

    def saved(self, name: str) -> float | None:
        """How far a ``/stats`` total moved during the run, or None if unreadable."""
        try:
            return self.stats["gateway"][name] - self.stats_before["gateway"][name]
        except KeyError:
            return None


def read_stats(client: httpx.Client, headers: dict[str, str]) -> dict[str, Any]:
    """``/stats``, or nothing where this key may not read it."""
    r = client.get("/stats", headers=headers)
    return r.json() if r.status_code == 200 else {}


def run_demo(
    client: httpx.Client, workload: list[DemoRequest], api_key: str | None = None
) -> DemoResult:
    """Send ``workload`` one request at a time through ``client`` (an
    ``httpx.Client`` with the gateway as base URL)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    res = DemoResult(stats_before=read_stats(client, headers))
    start = time.perf_counter()
    for req in workload:
        t0 = time.perf_counter()
        if req.body.get("stream"):
            with client.stream(
                "POST", "/v1/chat/completions", json=req.body, headers=headers
            ) as r:
                r.read()
        else:
            r = client.post("/v1/chat/completions", json=req.body, headers=headers)
        dt = time.perf_counter() - t0
        res.requests += 1
        if r.status_code != 200:
            res.errors += 1
            res.first_error = res.first_error or f"HTTP {r.status_code}: {r.text[:300]}"
            continue
        outcome = r.headers.get("x-softmaxx", "unknown")
        res.outcomes[outcome] += 1
        res.latency_s[outcome].append(dt)
    res.wall_s = time.perf_counter() - start
    res.stats = read_stats(client, headers)
    return res


def format_report(res: DemoResult) -> str:
    lines = [
        f"Sent {res.requests} chat requests in {res.wall_s:.1f} s "
        f"({res.errors} errors).",
    ]
    if res.errors:
        lines.append(f"First error: {res.first_error}")
    if not res.answered:
        return "\n".join(lines)
    lines += [
        "",
        "| outcome | requests | share | p50 latency |",
        "|---|---:|---:|---:|",
    ]
    for outcome, n in sorted(res.outcomes.items(), key=lambda kv: -kv[1]):
        p50 = statistics.median(res.latency_s[outcome]) * 1000
        lines.append(f"| {outcome} | {n} | {n / res.answered:.0%} | {p50:.1f} ms |")
    lines += [
        "",
        f"{res.avoided} of {res.answered} answers ({res.avoided_frac:.0%}) "
        "never reached the model.",
    ]
    tokens, dollars = res.saved("saved_tokens"), res.saved("saved_dollars")
    if tokens is None or dollars is None:
        lines.append("Tokens and dollars saved: not shown, this key may not read /stats.")
    else:
        lines.append(f"Tokens saved: {tokens:,}; dollars saved: ${dollars:.4f}.")
    miss = res.latency_s.get("miss")
    hit = res.latency_s.get("hit")
    if miss and hit:
        speedup = statistics.median(miss) / max(statistics.median(hit), 1e-9)
        lines.append(f"A cache hit answers {speedup:.0f}x faster than a miss (p50).")
    return "\n".join(lines)


@contextmanager
def local_client(time_scale: float = 0.05, price_per_mtok: float = 0.60) -> Iterator[httpx.Client]:
    """A client of a gateway on a free local port, in front of the mock backend and
    with posterior admission and the semantic cache on."""
    import uvicorn

    from softmaxx.gateway.app import create_app
    from softmaxx.gateway.backends import MockBackend
    from softmaxx.gateway.response_cache import ResponseCache
    from softmaxx.gateway.semantic import SemanticCache

    app = create_app(
        MockBackend(time_scale=time_scale),
        cache=ResponseCache(admission_threshold=0.3),
        semantic=SemanticCache(threshold=0.9),
        dollars_per_mtok=price_per_mtok,
    )
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    # Naming TCP matters: asyncio turns Nagle's algorithm off only for a socket that
    # does, and with it on every answer comes 40 ms late.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        thread = threading.Thread(target=server.run, args=([sock],), daemon=True)
        thread.start()
        url = "http://{}:{}".format(*sock.getsockname())
        # The socket listens already, so an early request waits instead of failing.
        # trust_env off: a proxy set for the internet must not be asked for localhost.
        try:
            with httpx.Client(base_url=url, timeout=60.0, trust_env=False) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="softmaxx-demo",
        description="Send a support-bot workload through the gateway and show what it saved.",
    )
    add_version_flag(p)
    p.add_argument("--url", help="running gateway base URL (default: start one with a mock model)")
    p.add_argument("--api-key", help="API key, if the gateway requires one")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--time-scale",
        type=float,
        default=0.05,
        help="mock backend latency scale for the gateway it starts",
    )
    p.add_argument("--json", action="store_true", help="print the raw /stats JSON too")
    args = p.parse_args(argv)

    workload = demo_workload(args.requests, seed=args.seed)
    if args.url:
        source = httpx.Client(base_url=args.url.rstrip("/"), timeout=60.0)
    else:
        source = local_client(time_scale=args.time_scale)
    with source as client:
        res = run_demo(client, workload, api_key=args.api_key)
    print(format_report(res))
    if args.json:
        print(json.dumps(res.stats, indent=2))
    if not res.answered:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
