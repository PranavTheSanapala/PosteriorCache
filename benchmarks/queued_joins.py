"""Joining a call that is still queued: chat traffic over a batch job.

A nightly job precomputes answers to ``QUESTIONS`` FAQ entries as batch-class
requests, all submitted at once. Meanwhile chat clients (Poisson arrivals)
ask the same questions, so many of them join a call that is still waiting in
the batch queue. A second scenario sends bursts of identical streams at a
saturated gateway.

Drives the real gateway app over ASGI on a virtual-time loop, so results are
deterministic. Run it against an older checkout by putting that checkout's
``src`` first on ``PYTHONPATH``.

    python benchmarks/queued_joins.py
"""

from __future__ import annotations

import asyncio
import random
import statistics

import httpx
from cost_routing import VirtualTimeLoop

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.scheduler import DeadlineScheduler

SLOTS = 8
RESERVE = 2
CALL_S = 1.0
QUESTIONS = 400
CHAT_RATE = 4.0
CHAT_S = 40.0
SLO_S = 3.0
BURSTS = 20
BURST_SIZE = 8
URL = "/v1/chat/completions"
BATCH = {"X-PosteriorCache-Priority": "batch"}


class Backend:
    """Every answer takes ``CALL_S`` seconds."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, body: dict) -> dict:
        self.calls += 1
        await asyncio.sleep(CALL_S)
        message = {"role": "assistant", "content": "an answer"}
        return {
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }

    async def stream(self, body: dict):
        from posteriorcache.gateway.streaming import response_to_chunks

        for chunk in response_to_chunks(await self.complete(body)):
            yield chunk


def ask(question: int, stream: bool = False) -> dict:
    content = f"FAQ entry {question}"
    return {"model": "m", "temperature": 0, "stream": stream, "messages": [{"role": "user", "content": content}]}


def gateway(**kwargs) -> tuple[Backend, httpx.AsyncClient]:
    loop = asyncio.get_running_loop()
    backend = Backend()
    scheduler = DeadlineScheduler(SLOTS, clock=loop.time, batch_reserve=RESERVE)
    transport = httpx.ASGITransport(app=create_app(backend, scheduler=scheduler, **kwargs))
    client = httpx.AsyncClient(transport=transport, base_url="http://gw", timeout=None)
    return backend, client


async def chat_over_batch() -> None:
    loop = asyncio.get_running_loop()
    rng = random.Random(0)
    backend, client = gateway(default_slo_s=SLO_S)
    latency: list[float] = []

    async def chat() -> None:
        start = loop.time()
        reply = await client.post(URL, json=ask(rng.randrange(QUESTIONS)))
        latency.append(loop.time() - start if reply.status_code == 200 else float("inf"))

    begin = loop.time()
    job = [asyncio.create_task(client.post(URL, json=ask(q), headers=BATCH)) for q in range(QUESTIONS)]
    await asyncio.sleep(0.01)
    chats = []
    while loop.time() < begin + CHAT_S:
        await asyncio.sleep(rng.expovariate(CHAT_RATE))
        chats.append(asyncio.create_task(chat()))
    await asyncio.gather(*chats, *job)
    latency.sort()
    in_slo = sum(t <= SLO_S for t in latency) / len(latency)
    print(
        f"| chat over batch | {len(latency)} | {in_slo:.1%} | {statistics.median(latency):.2f} | "
        f"{latency[int(0.99 * (len(latency) - 1))]:.2f} | {backend.calls} |"
    )


async def stream_bursts() -> None:
    loop = asyncio.get_running_loop()
    backend, client = gateway()
    latency: list[float] = []

    async def stream(question: int) -> None:
        start = loop.time()
        await client.post(URL, json=ask(question, stream=True))
        latency.append(loop.time() - start)

    await asyncio.gather(*(stream(q) for q in range(BURSTS) for _ in range(BURST_SIZE)))
    latency.sort()
    print(
        f"| stream bursts | {len(latency)} | - | {statistics.median(latency):.2f} | "
        f"{latency[int(0.99 * (len(latency) - 1))]:.2f} | {backend.calls} |"
    )


async def main() -> None:
    print("| scenario | requests | in SLO | p50 (s) | p99 (s) | backend calls |")
    print("|---|---|---|---|---|---|")
    await chat_over_batch()
    await stream_bursts()


if __name__ == "__main__":
    loop = VirtualTimeLoop()
    try:
        loop.run_until_complete(main())
    finally:
        loop.close()
