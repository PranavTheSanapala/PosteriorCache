"""What a running batch costs the people who chat, in front of a real model server.

Streamed chat requests arrive at random (the same arrivals for every setup) while one
Batch API job runs behind them, through a real gateway process. For each setup it
reports how much of the chat was served, how long the first token took, how fast the
words then came, and how many batch lines were finished meanwhile. Measuring starts
``--settle`` seconds after the first chat; under overload that has to be more than the
30 seconds after which batch lines may go ahead of chat.

Prompts are new in every run and answers have a fixed length, so no run gets help from
a cache or stops early.

Usage: taskset -c 3 python benchmarks/batch_overload_real.py http://localhost:8000 \\
           --model Qwen3-0.6B --rate 8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import subprocess
import sys
import time

import httpx
from soak import free_port

# name: (a batch runs, gateway flags for a number of slots)
SETUPS = {
    "no batch": (False, lambda slots: []),
    "any free slot": (True, lambda slots: ["--batch-beside-chat", str(slots)]),
    "and 2048 prompt tokens (default)": (True, lambda slots: []),
    "a quarter of the slots": (True, lambda slots: ["--batch-chat-tokens", "1000000"]),
    "one slot": (True, lambda slots: ["--batch-beside-chat", "1"]),
    "no slot of its own": (True, lambda slots: ["--batch-min-slots", "0"]),
}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else float("nan")


async def chat(client: httpx.AsyncClient, args, tag: str, i: int, out: list[dict]) -> None:
    body = {
        "model": args.model, "max_tokens": args.chat_tokens, "ignore_eos": True, "stream": True,
        "temperature": 0.7,
        "messages": [{"role": "user", "content": f"({tag}-{i}) Tell me something about the number {i}."}],
    }
    row = {"start": time.monotonic(), "status": 0, "tokens": 0}
    out.append(row)
    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
        row["status"] = r.status_code
        async for line in r.aiter_lines():
            if not line.startswith("data: {"):
                continue
            choices = json.loads(line[6:]).get("choices")
            if choices and any(choices[0]["delta"].get(k) for k in ("content", "reasoning", "reasoning_content")):
                row.setdefault("first", time.monotonic())
                row["last"] = time.monotonic()
                row["tokens"] += 1


def job(args, tag: str) -> str:
    return "\n".join(json.dumps({
        "custom_id": str(i), "method": "POST", "url": "/v1/chat/completions", "body": {
            "model": args.model, "max_tokens": args.line_tokens, "ignore_eos": True,
            "messages": [{"role": "user", "content": f"({tag}-{i}) Summarize: " + " ".join(
                random.Random(f"{tag}{i}").choices(WORDS, k=args.line_words))}],
        }}) for i in range(args.lines))


WORDS = "the order arrived late and our customer asked for a refund on two of the five items".split()


async def run(args, setup: str) -> dict:
    with_batch, flags = SETUPS[setup]
    port, tag = free_port(), f"{time.time_ns()}"
    gateway = subprocess.Popen([
        sys.executable, "-m", "softmaxx.gateway", "--port", str(port),
        "--upstream", f"{args.server}/v1", "--max-concurrency", str(args.slots),
        "--slo-ms", str(args.slo_ms), *flags(args.slots),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    limits = httpx.Limits(max_connections=None)
    try:
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=600, limits=limits
        ) as client:
            for _ in range(300):
                try:
                    (await client.get("/healthz")).raise_for_status()
                    break
                except httpx.HTTPError:
                    await asyncio.sleep(0.1)
            batch_id = None

            async def lines_done() -> int:
                if batch_id is None:
                    return 0
                return (await client.get(f"/v1/batches/{batch_id}")).json()["request_counts"]["completed"]

            rng, rows, tasks = random.Random(args.seed), [], []
            start = time.monotonic()
            at, done_before, measured_from = start, None, start + args.settle
            end = measured_from + args.seconds
            # Chat first, so that the batch meets a busy gateway.
            started_batch = False
            while (at := at + rng.expovariate(args.rate)) < end:
                if at - start > 3 and with_batch and not started_batch:
                    started_batch = True
                    file = (await client.post(
                        "/v1/files", files={"file": ("job.jsonl", job(args, tag))}, data={"purpose": "batch"}
                    )).raise_for_status().json()
                    batch_id = (await client.post("/v1/batches", json={
                        "input_file_id": file["id"], "endpoint": "/v1/chat/completions",
                        "completion_window": "24h",
                    })).raise_for_status().json()["id"]
                if done_before is None and at >= measured_from:
                    done_before = await lines_done()
                await asyncio.sleep(max(0.0, at - time.monotonic()))
                tasks.append(asyncio.create_task(chat(client, args, tag, len(tasks), rows)))
            done = await lines_done() - (done_before or 0)
            if batch_id:
                await client.post(f"/v1/batches/{batch_id}/cancel")
            await asyncio.gather(*tasks)
    finally:
        gateway.terminate()
        gateway.wait(timeout=90)
    rows = [r for r in rows if r["start"] >= measured_from]
    served = [r for r in rows if r["status"] == 200 and r["tokens"]]
    odd = [r for r in rows if r not in served and r["status"] != 429]
    return {
        "setup": setup, "sent": len(rows), "served": len(served) / len(rows), "errors": len(odd),
        "ttft": [r["first"] - r["start"] for r in served],
        "tpot": [(r["last"] - r["first"]) / (r["tokens"] - 1) for r in served if r["tokens"] > 1],
        "lines": done,
    }


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("server")
    p.add_argument("--model", required=True)
    p.add_argument("--rate", type=float, required=True, help="chat requests a second")
    p.add_argument("--setups", type=lambda s: s.split(","), default=list(SETUPS))
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--slo-ms", type=float, default=2000)
    p.add_argument("--chat-tokens", type=int, default=32)
    p.add_argument("--line-tokens", type=int, default=128)
    p.add_argument("--line-words", type=int, default=30)
    p.add_argument("--lines", type=int, default=400)
    p.add_argument("--settle", type=float, default=40)
    p.add_argument("--seconds", type=float, default=45)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    results: dict[str, list[dict]] = {name: [] for name in args.setups}
    for r in range(args.rounds):
        k = r % len(args.setups)
        for name in args.setups[k:] + args.setups[:k]:
            row = await run(args, name)
            results[name].append(row)
            print(f"{name}: {row['served']:.1%} of {row['sent']}, {row['lines']} lines, {row['errors']} errors",
                  file=sys.stderr, flush=True)
    print("| Batch work has | Chat served | by round | First token, median / p95 | Time per token, median / p95 "
          "| Batch lines a minute |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, rows in results.items():
        by_round = ", ".join(f"{r['served']:.0%}" for r in rows)
        ttft, tpot = (sum((r[k] for r in rows), []) for k in ("ttft", "tpot"))
        print(f"| {name} | {statistics.mean(r['served'] for r in rows):.1%} "
              f"| {by_round} "
              f"| {percentile(ttft, .5):.2f} / {percentile(ttft, .95):.2f} s "
              f"| {percentile(tpot, .5) * 1000:.0f} / {percentile(tpot, .95) * 1000:.0f} ms "
              f"| {sum(r['lines'] for r in rows) * 60 / args.seconds / len(rows):.0f} |")


if __name__ == "__main__":
    asyncio.run(main())
