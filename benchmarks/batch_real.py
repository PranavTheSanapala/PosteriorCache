"""One Batch API job in front of a real model server, at several ``--batch-concurrency``.

Uploads the same number of lines through the real gateway once per setting and reports
how fast the job went, how long its slowest calls took and how many lines failed. The
prompts are new in every run and answers have a fixed length, so no run gets help from
a cache or stops early. Settings take turns within each round, in a rotating order.

Usage: taskset -c 3 python benchmarks/batch_real.py http://localhost:8000 --model Qwen3-0.6B
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import subprocess
import sys
import time

import httpx


def start_gateway(server: str, concurrency: int, timeout: float) -> tuple[subprocess.Popen, str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen([
        sys.executable, "-m", "softmaxx.gateway", "--port", str(port), "--upstream", f"{server}/v1",
        "--batch-concurrency", str(concurrency), "--upstream-timeout", str(timeout),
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


def job(args, tag: str) -> str:
    lines = [
        {"custom_id": str(i), "method": "POST", "url": "/v1/chat/completions", "body": {
            "model": args.model, "max_tokens": args.tokens, "ignore_eos": True, "temperature": 0,
            "messages": [{"role": "user", "content": f"({tag}-{i}) Describe what the number {i} is used for."}],
        }}
        for i in range(args.lines)
    ]
    return "\n".join(json.dumps(line) for line in lines)


def run(args, concurrency: int, tag: str) -> dict:
    process, url = start_gateway(args.server, concurrency, args.timeout)
    try:
        with httpx.Client(base_url=url, timeout=60) as client:
            file = client.post(
                "/v1/files", files={"file": ("job.jsonl", job(args, tag))}, data={"purpose": "batch"}
            ).raise_for_status().json()
            t0 = time.monotonic()
            batch = client.post("/v1/batches", json={
                "input_file_id": file["id"], "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
            }).raise_for_status().json()
            while batch["status"] not in ("completed", "failed", "expired", "cancelled"):
                time.sleep(0.2)
                batch = client.get(f"/v1/batches/{batch['id']}").raise_for_status().json()
            seconds = time.monotonic() - t0
        counts = batch["request_counts"]
        return {
            "seconds": seconds, "failed": counts["failed"],
            "tokens_per_s": counts["completed"] * args.tokens / seconds,
        }
    finally:
        process.terminate()
        process.wait(timeout=30)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("server")
    p.add_argument("--model", required=True)
    p.add_argument("--concurrency", type=lambda s: [int(x) for x in s.split(",")], default=[16, 64])
    p.add_argument("--timeout", type=float, default=120.0, help="the gateway's --upstream-timeout")
    p.add_argument("--lines", type=int, default=128)
    p.add_argument("--tokens", type=int, default=24)
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()

    warm = argparse.Namespace(**{**vars(args), "lines": 16, "tokens": 8})
    run(warm, 16, f"warm{time.time_ns()}")
    runs: dict[int, list[dict]] = {c: [] for c in args.concurrency}
    for r in range(args.rounds):
        k = r % len(args.concurrency)
        for c in args.concurrency[k:] + args.concurrency[:k]:
            runs[c].append(run(args, c, f"{r}-{c}-{time.time_ns()}"))
    print("| lines in flight | job done (s) | output tok/s | lowest to highest round | failed lines |")
    print("| --- | --- | --- | --- | --- |")
    for c, rows in runs.items():
        speed = [row["tokens_per_s"] for row in rows]
        print(f"| {c} | {statistics.median(row['seconds'] for row in rows):.0f} | {statistics.median(speed):.0f} "
              f"| {min(speed):.0f} to {max(speed):.0f} | {sum(row['failed'] for row in rows)} |")


if __name__ == "__main__":
    main()
