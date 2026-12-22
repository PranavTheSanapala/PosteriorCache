"""Batch API benchmark: an offline eval job submitted through ``/v1/batches``
versus the same job sent by a client-side loop, with live chat traffic.

Everything runs through the real gateway app (FastAPI over httpx's ASGI
transport) in front of a ``MockBackend`` whose call times follow the cost
model, on a virtual-time event loop, so a 3-minute run takes seconds. The
gateway's ``DeadlineScheduler`` allows ``MAX_CONCURRENCY`` upstream calls.

* chat: Poisson arrivals, 64-token answers, ``SLO_S`` deadline.
* eval job: ``JOB_LINES`` 256-token requests over ``JOB_PROMPTS`` distinct
  prompts (re-runs and overlapping eval sets repeat prompts).

Setups:

* ``client loop``: a script keeps ``CLIENT_CONCURRENCY`` job requests in
  flight as ordinary (interactive) gateway calls and retries 429s after a
  pause; the repeats still hit the response cache, but job calls compete
  with chat for every slot.
* ``Batch API``: the job is uploaded as JSONL and run with ``POST
  /v1/batches`` (``batch_concurrency`` = ``CLIENT_CONCURRENCY``); its lines
  become ``batch``-priority calls that only use spare slots, with
  ``batch_reserve`` slots set aside for them.

    python benchmarks/batch_api.py
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics

import httpx
from cost_routing import VirtualTimeLoop

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.scheduler import DeadlineScheduler

MAX_CONCURRENCY = 8
CLIENT_CONCURRENCY = 16
SLO_S = 2.0
DURATION_S = 180.0
CHAT_TOKENS = 64
JOB_TOKENS = 256
JOB_LINES = 600
JOB_PROMPTS = 400
RATES = (6.0, 10.0)
SETUPS = ("chat only", "client loop", "Batch API r=2", "Batch API r=4")
URL = "/v1/chat/completions"


def chat_body(i: int) -> dict:
    content = f"chat {i}: what is the status of ticket {i}?"
    return {"model": "m", "messages": [{"role": "user", "content": content}],
            "max_tokens": CHAT_TOKENS, "temperature": 0}


def job_lines(rng: random.Random) -> list[dict]:
    prompts = [f"eval item {k}: summarise the attached contract clause {k}." for k in range(JOB_PROMPTS)]
    picks = prompts + [rng.choice(prompts) for _ in range(JOB_LINES - JOB_PROMPTS)]
    rng.shuffle(picks)
    return [
        {"custom_id": str(i), "method": "POST", "url": URL,
         "body": {"model": "m", "messages": [{"role": "user", "content": p}],
                  "max_tokens": JOB_TOKENS, "temperature": 0}}
        for i, p in enumerate(picks)
    ]


async def run(setup: str, rate: float, seed: int = 0) -> dict:
    loop = asyncio.get_running_loop()
    rng = random.Random(seed)
    reserve = int(setup.split("r=")[1]) if "r=" in setup else 0
    sched = DeadlineScheduler(MAX_CONCURRENCY, clock=loop.time, batch_reserve=reserve)
    backend = MockBackend()
    app = create_app(backend, scheduler=sched, default_slo_s=SLO_S,
                     batch_concurrency=CLIENT_CONCURRENCY)
    app.state.batches.max_retry_after = 0.25
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw",
                               timeout=None)
    base = loop.time()
    end = base + DURATION_S
    latencies: list[float] = []
    job_done_at: float | None = None
    job_ok = 0
    lines = job_lines(rng)

    async def chat(i: int) -> None:
        start = loop.time()
        r = await client.post(URL, json=chat_body(i))
        latencies.append(loop.time() - start if r.status_code == 200 else float("inf"))

    async def client_loop() -> None:
        nonlocal job_done_at
        queue = list(reversed(lines))

        async def worker() -> None:
            nonlocal job_ok
            while queue:
                item = queue.pop()
                for _ in range(50):  # a polite client: honour 429 Retry-After
                    r = await client.post(URL, json=item["body"])
                    if r.status_code != 429:
                        break
                    await asyncio.sleep(0.25)
                job_ok += r.status_code == 200

        await asyncio.gather(*(worker() for _ in range(CLIENT_CONCURRENCY)))
        job_done_at = loop.time()

    async def batch_api() -> None:
        nonlocal job_done_at, job_ok
        content = "\n".join(json.dumps(x) for x in lines).encode()
        up = await client.post("/v1/files", files={"file": ("job.jsonl", content)},
                               data={"purpose": "batch"})
        batch = (await client.post("/v1/batches", json={
            "input_file_id": up.json()["id"], "endpoint": URL, "completion_window": "24h",
        })).json()
        await app.state.batches.tasks[batch["id"]]
        job_done_at = loop.time()
        job_ok = app.state.batches.batches[batch["id"]]["request_counts"]["completed"]

    job = None
    if setup == "client loop":
        job = asyncio.create_task(client_loop())
    elif setup.startswith("Batch API"):
        job = asyncio.create_task(batch_api())
    chats, t, i = [], base, 0
    while True:
        t += rng.expovariate(rate)
        if t >= end:
            break
        await asyncio.sleep(t - loop.time())
        chats.append(asyncio.create_task(chat(i)))
        i += 1
    await asyncio.gather(*chats)
    if job is not None:
        await job
    await client.aclose()
    lat = sorted(latencies)
    return {
        "slo": sum(x <= SLO_S for x in lat) / len(lat),
        "p50": statistics.median(lat),
        "p99": lat[int(0.99 * (len(lat) - 1))],
        "job_s": None if job_done_at is None else job_done_at - base,
        "job_ok": job_ok,
        "calls": backend.calls,
    }


def fmt_ms(x: float) -> str:
    return "inf" if x == float("inf") else f"{x * 1000:.0f}"


async def main() -> None:
    print(f"{MAX_CONCURRENCY} upstream slots, {DURATION_S:.0f} s of chat, SLO {SLO_S:.0f} s; "
          f"job {JOB_LINES} lines x {JOB_TOKENS} tokens over {JOB_PROMPTS} distinct prompts\n")
    print("| chat req/s | setup | chat in SLO | chat p50 (ms) | chat p99 (ms) | job lines ok | job done (s) | backend calls |")
    print("|---|---|---|---|---|---|---|---|")
    for rate in RATES:
        for setup in SETUPS:
            r = await run(setup, rate)
            job = "-" if r["job_s"] is None else f"{r['job_s']:.0f}"
            print(f"| {rate:.0f} | {setup} | {r['slo']:.1%} | {fmt_ms(r['p50'])} | "
                  f"{fmt_ms(r['p99'])} | {r['job_ok'] if r['job_s'] else '-'} | {job} | {r['calls']} |")


if __name__ == "__main__":
    loop = VirtualTimeLoop()
    try:
        loop.run_until_complete(main())
    finally:
        loop.close()
