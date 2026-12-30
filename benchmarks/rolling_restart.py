"""Rolling deploy test on real gateway processes: which requests get dropped?

Part 1: two gateways behind a small load balancer that probes ``/readyz`` every
``PROBE_S`` seconds and sends each request, on a new connection and without
retries, to the next gateway it believes is ready. Under steady Poisson load
both gateways are restarted one after the other with different ``--drain-delay``
settings. SIGTERM is sent right after a probe, so the balancer takes a full
interval to notice (the worst case). We count requests that did not come back complete.

Part 2: one gateway holds a stream longer than the orchestrator's grace period,
after which it gets SIGKILL. We check whether the cache snapshot was saved.

Usage: python benchmarks/rolling_restart.py
"""

from __future__ import annotations

import asyncio
import itertools
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

PROBE_S = 1.0  # load balancer's readiness probe interval
RATE = 80.0  # req/s offered over both gateways
SETTLE_S = 2.0  # steady load before, between and after restarts
DELAYS = (0.0, 0.5, 1.5)
GRACE_S = 5.0  # part 2: SIGTERM to SIGKILL


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spawn(port: int, *flags: str) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "softmaxx.gateway", "--upstream=mock", f"--port={port}", *flags]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def ready(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=1) as client:
            return (await client.get(url + "/readyz")).status_code == 200
    except httpx.TransportError:
        return False


async def until_ready(url: str) -> None:
    while not await ready(url):
        await asyncio.sleep(0.05)


class Balancer:
    """Round robin over the gateways that passed their last readiness probe."""

    def __init__(self, urls: list[str]) -> None:
        self.urls, self.up, self.turn = urls, set(urls), itertools.count()
        self.probed = asyncio.Event()

    async def probe_forever(self) -> None:
        while True:
            for url in self.urls:
                (self.up.add if await ready(url) else self.up.discard)(url)
            self.probed.set()
            await asyncio.sleep(PROBE_S)

    def pick(self) -> str:
        up = [u for u in self.urls if u in self.up] or self.urls
        return up[next(self.turn) % len(up)]


async def rolling_restart(delay: float) -> dict:
    ports = [free_port(), free_port()]
    flags = [f"--drain-delay={delay}"]
    procs = {p: spawn(p, *flags) for p in ports}
    urls = {p: f"http://127.0.0.1:{p}" for p in ports}
    balancer = Balancer(list(urls.values()))
    results: list[bool] = []
    shutdown_s: list[float] = []
    ssl = httpx.create_ssl_context()  # shared: building one per request is slow

    async def send(i: int) -> None:
        body = {"model": "m", "stream": True, "max_tokens": 16,
                "messages": [{"role": "user", "content": f"question {i}"}]}
        try:
            async with httpx.AsyncClient(timeout=30, verify=ssl) as client:
                r = await client.post(balancer.pick() + "/v1/chat/completions", json=body)
            results.append(r.status_code == 200 and "[DONE]" in r.text)
        except httpx.TransportError:
            results.append(False)

    async def load() -> None:
        rng, tasks = random.Random(1), []
        try:
            for i in itertools.count():
                tasks.append(asyncio.create_task(send(i)))
                await asyncio.sleep(rng.expovariate(RATE))
        except asyncio.CancelledError:
            await asyncio.gather(*tasks)

    try:
        await asyncio.gather(*(until_ready(u) for u in urls.values()))
        prober, loader = asyncio.create_task(balancer.probe_forever()), asyncio.create_task(load())
        await asyncio.sleep(SETTLE_S)
        for port in ports:
            balancer.probed.clear()  # worst case: SIGTERM lands just after a probe
            await balancer.probed.wait()
            start = time.perf_counter()
            procs[port].send_signal(signal.SIGTERM)
            while procs[port].poll() is None:
                await asyncio.sleep(0.02)
            shutdown_s.append(time.perf_counter() - start)
            procs[port] = spawn(port, *flags)
            await until_ready(urls[port])
            await asyncio.sleep(SETTLE_S)  # longer than a probe: back in rotation
        loader.cancel()
        await loader
        prober.cancel()
    finally:
        for proc in procs.values():
            proc.kill()
            proc.wait()
    return {"sent": len(results), "failed": results.count(False), "shutdown_s": max(shutdown_s)}


async def long_stream(drain_timeout: int, tmp: Path) -> dict:
    port, snap = free_port(), tmp / f"cache-{drain_timeout}.jsonl"
    proc = spawn(port, f"--drain-timeout={drain_timeout}", f"--cache-snapshot={snap}")
    url = f"http://127.0.0.1:{port}"
    try:
        await until_ready(url)
        body = {"model": "m", "stream": True, "max_tokens": 100_000,
                "messages": [{"role": "user", "content": "write a novel"}]}
        async with httpx.AsyncClient(timeout=30) as client:
            async with client.stream("POST", url + "/v1/chat/completions", json=body) as r:
                chunks = r.aiter_bytes()  # keep a reference: collecting it closes the stream
                await anext(chunks)
                start = time.perf_counter()
                proc.send_signal(signal.SIGTERM)
                while proc.poll() is None and time.perf_counter() - start < GRACE_S:
                    await asyncio.sleep(0.02)
                killed = proc.poll() is None
                took = time.perf_counter() - start
                proc.kill()
    finally:
        proc.kill()
        proc.wait()
    return {"killed": killed, "seconds": took, "saved": snap.exists()}


async def main() -> None:
    # One at a time: the settings must not compete for CPU.
    print(f"2 gateways, {RATE:.0f} req/s, readiness probe every {PROBE_S:.0f} s, both restarted\n")
    print("| --drain-delay | requests | failed | failed % | slowest shutdown s |")
    print("|---:|---:|---:|---:|---:|")
    for delay in DELAYS:
        r = await rolling_restart(delay)
        print(f"| {delay:g} s | {r['sent']} | {r['failed']} | {r['failed'] / r['sent']:.1%} | "
              f"{r['shutdown_s']:.1f} |")
    print(f"\nOne open 100,000-token stream, SIGKILL {GRACE_S:.0f} s after SIGTERM\n")
    print("| --drain-timeout | exit | after s | snapshot saved |")
    print("|---:|---|---:|---|")
    with tempfile.TemporaryDirectory() as d:
        for timeout in (0, 3):
            r = await long_stream(timeout, Path(d))
            print(f"| {timeout or 'none (0)'} | {'SIGKILL' if r['killed'] else 'clean'} | "
                  f"{r['seconds']:.1f} | {'yes' if r['saved'] else 'no'} |")


if __name__ == "__main__":
    asyncio.run(main())
