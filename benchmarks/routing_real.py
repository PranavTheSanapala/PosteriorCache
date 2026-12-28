"""Replica routing in front of real model servers.

Sends the same prompts through the real gateway once per routing policy and asks the
servers, not our own bookkeeping, how much of each prompt they had cached
(``cached_tokens`` in their answers, added up in the gateway's ``/stats``).

Every prompt is unique, so the gateway's own response cache never answers one, and
starts with one of ``--prefixes`` system prompts. The servers' prefix caches are
emptied before each run. That takes vLLM with ``VLLM_SERVER_DEV_MODE=1`` and
``--enable-prompt-tokens-details``; docs/results/routing-real.md has the commands.

Usage: python benchmarks/routing_real.py http://localhost:8000 http://localhost:8001
"""

from __future__ import annotations

import argparse
import asyncio
import socket
import statistics
import subprocess
import sys
import time

import httpx

from softmaxx.loadgen import LoadConfig, run_load, shared_prefix_prompts, summarize

POLICIES = ("round_robin", "least_loaded", "cache_aware")


def start_gateway(servers: list[str], policy: str) -> tuple[subprocess.Popen, str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen([
        sys.executable, "-m", "softmaxx.gateway", "--port", str(port), "--route", policy,
        "--upstream", ",".join(f"{s}/v1" for s in servers),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 60
    while True:
        try:
            httpx.get(f"{url}/healthz").raise_for_status()
            return process, url
        except httpx.HTTPError:
            if process.poll() is not None or time.monotonic() > deadline:
                process.kill()
                raise
            time.sleep(0.2)


def server_counts(server: str) -> tuple[float, float]:
    """vLLM's own count of prompt tokens looked up and found in its prefix cache."""
    found = {"queries": 0.0, "hits": 0.0}
    for line in httpx.get(f"{server}/metrics").text.splitlines():
        for name in found:
            if line.startswith(f"vllm:prefix_cache_{name}_total"):
                found[name] += float(line.rsplit(" ", 1)[1])
    return found["queries"], found["hits"]


def run(servers: list[str], policy: str, prompts, args) -> dict:
    for server in servers:
        httpx.post(f"{server}/reset_prefix_cache", timeout=30).raise_for_status()
    before = [server_counts(s) for s in servers]
    process, url = start_gateway(servers, policy)
    try:
        cfg = LoadConfig(base_url=url, model=args.model, max_tokens=args.max_tokens,
                         concurrency=args.concurrency, extra_body={"ignore_eos": True})
        results, duration = asyncio.run(run_load(cfg, prompts))
        router = httpx.get(f"{url}/stats").json()["router"]
    finally:
        process.terminate()
        process.wait(timeout=30)
    after = [server_counts(s) for s in servers]
    s = summarize(results, cfg, duration)
    replicas = router["replicas"]
    if s["failed"] or any(r["cached_tokens"] is None for r in replicas):
        raise SystemExit(f"{s['failed']} requests failed, or a server does not report cached_tokens")
    sent = sum(r["prompt_tokens"] for r in replicas)
    return {
        "policy": policy,
        "reuse": sum(r["cached_tokens"] for r in replicas) / sent,
        "expected": sum(r["expected_cached_tokens"] for r in replicas) / sent,
        "metrics": sum(a[1] - b[1] for a, b in zip(after, before, strict=True))
        / sum(a[0] - b[0] for a, b in zip(after, before, strict=True)),
        "spread": "/".join(str(r["requests"]) for r in replicas),
        "p50": s["median_ttft_ms"],
        "p99": s["p99_ttft_ms"],
        "req_s": s["request_throughput"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("servers", nargs="+", help="model servers, without /v1")
    p.add_argument("--model", default="qwen")
    p.add_argument("--requests", type=int, default=60)
    p.add_argument("--prefixes", type=int, default=12)
    p.add_argument("--prefix-tokens", type=int, default=1000)
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()

    # The first prompts after a start are slow on a CPU, whoever gets them.
    warm = shared_prefix_prompts(2, args.prefix_tokens, 24, 2, seed=999)
    for server in args.servers:
        for messages in warm:
            httpx.post(f"{server}/v1/chat/completions", timeout=300, json={
                "model": args.model, "messages": messages, "max_tokens": 4}).raise_for_status()

    print("| round | routing | reuse, reported by the servers | reuse, vLLM's /metrics "
          "| reuse the router expected | requests per server | TTFT p50 (ms) | TTFT p99 (ms) | req/s |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    rows = []
    for n in range(args.rounds):
        prompts = shared_prefix_prompts(args.requests, args.prefix_tokens, 24, args.prefixes, seed=n)
        # Another order each round, so a drift of the machine favours nobody.
        for policy in POLICIES[n % 3 :] + POLICIES[: n % 3]:
            r = run(args.servers, policy, prompts, args)
            rows.append(r)
            expected = f"{r['expected']:.0%}" if policy == "cache_aware" else ""
            print(f"| {n + 1} | {policy} | {r['reuse']:.0%} | {r['metrics']:.0%} | {expected} "
                  f"| {r['spread']} | {r['p50']:,.0f} | {r['p99']:,.0f} | {r['req_s']:.2f} |", flush=True)
    print("\nMedian over the rounds (lowest to highest):\n")
    print("| routing | prompt tokens reused | TTFT p50 (ms) | TTFT p99 (ms) | req/s |")
    print("| --- | --- | --- | --- | --- |")
    for policy in POLICIES:
        mine = [r for r in rows if r["policy"] == policy]
        cells = []
        for key, fmt in (("reuse", "{:.0%}"), ("p50", "{:,.0f}"), ("p99", "{:,.0f}"), ("req_s", "{:.2f}")):
            v = [r[key] for r in mine]
            cells.append(f"{fmt.format(statistics.median(v))} ({fmt.format(min(v))} to {fmt.format(max(v))})")
        print(f"| {policy} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
