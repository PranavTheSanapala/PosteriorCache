"""Batch API across gateway restarts: in-memory vs durable (--batch-state-dir).

A 2,000-line batch runs against an upstream that takes 5 ms per line, 16
lines in flight. The gateway is restarted (as on a deploy) each time the batch
reaches 25%, 50% and 75% of its lines. Without a state dir the batch is gone
after a restart, so the client resubmits it from scratch; with one the new
process resumes it and re-sends only lines without a journaled result. We
report upstream calls, wasted calls and time to the finished output file,
plus the journal's cost on a run with no restarts.

Usage: python benchmarks/batch_restart.py
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time

from posteriorcache.gateway.batches import BatchStore

LINES, CONCURRENCY, LATENCY_S = 2_000, 16, 0.005
RESTART_AT = (0.25, 0.50, 0.75)  # fraction of lines done when a deploy hits
URL = "/v1/chat/completions"


def batch_file(n: int) -> bytes:
    rows = []
    for i in range(n):
        body = {"model": "m", "messages": [{"role": "user", "content": f"grade answer {i}"}]}
        rows.append(json.dumps({"custom_id": f"r{i}", "method": "POST", "url": URL, "body": body}))
    return ("\n".join(rows) + "\n").encode()


class Upstream:
    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, url, body, headers):
        self.calls += 1
        await asyncio.sleep(LATENCY_S)
        return 200, {"choices": [{"message": {"content": "ok"}}]}, {}


async def run(durable: bool, restarts: tuple[float, ...]) -> dict:
    upstream = Upstream()
    content = batch_file(LINES)
    with tempfile.TemporaryDirectory() as tmp:
        state = tmp if durable else None
        start = time.perf_counter()
        store = BatchStore(upstream, concurrency=CONCURRENCY, state_dir=state)
        f = store.add_file(content, "batch", "in.jsonl", None)
        batch_id = store.create_batch({"input_file_id": f["id"], "endpoint": URL}, None, {})["id"]
        pending = list(restarts)
        while True:
            batch = store.batches[batch_id]
            if batch["status"] == "completed":
                break
            done = sum(batch["request_counts"][k] for k in ("completed", "failed"))
            if pending and done >= pending[0] * LINES:
                pending.pop(0)
                await store.aclose()  # deploy: the process goes away
                store = BatchStore(upstream, concurrency=CONCURRENCY, state_dir=state)
                if durable:
                    await store.resume()
                else:  # the batch is gone: the client uploads and submits again
                    f = store.add_file(content, "batch", "in.jsonl", None)
                    spec = {"input_file_id": f["id"], "endpoint": URL}
                    batch_id = store.create_batch(spec, None, {})["id"]
            await asyncio.sleep(0.002)
        elapsed = time.perf_counter() - start
        out = store.files[store.batches[batch_id]["output_file_id"]].content
        assert len(out.splitlines()) == LINES
        await store.aclose()
    return {"calls": upstream.calls, "wasted": upstream.calls - LINES, "seconds": elapsed}


async def main() -> None:
    rows = [
        ("in-memory, no restart", False, ()),
        ("durable, no restart", True, ()),
        ("in-memory, 3 restarts", False, RESTART_AT),
        ("durable, 3 restarts", True, RESTART_AT),
    ]
    print(f"{LINES} lines, {CONCURRENCY} in flight, {LATENCY_S * 1e3:.0f} ms per line, "
          f"restarts at {', '.join(f'{r:.0%}' for r in RESTART_AT)} done\n")
    print("| run | upstream calls | wasted calls | time to output (s) |")
    print("|---|---:|---:|---:|")
    for name, durable, restarts in rows:
        r = await run(durable, restarts)
        print(f"| {name} | {r['calls']:,} | {r['wasted']:,} | {r['seconds']:.2f} |")


if __name__ == "__main__":
    asyncio.run(main())
