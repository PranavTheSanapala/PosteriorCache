"""What one streamed token costs the gateway: CPU time of its process divided by
the tokens it passed on, behind a stand-in model server that sends as fast as it
can. CPU time, not waiting time, so a busy machine changes it little.

    python benchmarks/stream_cpu.py

To compare two versions, run it with PYTHONPATH set to each one's ``src``.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import subprocess
import sys
import time

import httpx
from soak import free_port, process

TOKENS = 500
STREAMS = 40  # per round
AT_ONCE = 8
ROUNDS = 5


async def model(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    def event(choice: dict) -> bytes:
        chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
                 "choices": [{"index": 0, "finish_reason": None, **choice}]}
        line = b"data: " + json.dumps(chunk).encode() + b"\n\n"
        return b"%x\r\n%s\r\n" % (len(line), line)

    word, last = event({"delta": {"content": " word"}}), event({"delta": {}, "finish_reason": "stop"})
    try:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next(int(h.split(b":")[1]) for h in head.lower().split(b"\r\n") if h.startswith(b"content-length"))
            await reader.readexactly(length)
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
            for _ in range(TOKENS):
                writer.write(word)
                await writer.drain()
                await asyncio.sleep(0)  # one token per packet, as a real server sends them
            writer.write(last + b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
    except (asyncio.IncompleteReadError, ConnectionError):
        writer.close()


async def measure(port: int, upstream_port: int, pid: int) -> list[float]:
    server = await asyncio.start_server(model, "127.0.0.1", upstream_port)  # kept until the loop ends
    costs = []
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
        while True:
            try:
                await client.get("/healthz")
                break
            except httpx.TransportError:
                await asyncio.sleep(0.1)
        gate = asyncio.Semaphore(AT_ONCE)

        async def one() -> None:
            body = {"model": "m", "stream": True, "temperature": 1, "messages": [{"role": "user", "content": "hi"}]}
            async with gate:
                text = (await client.post("/v1/chat/completions", json=body)).text
            assert text.count(" word") == TOKENS, text[-200:]

        await asyncio.gather(*(one() for _ in range(AT_ONCE)))  # warm up
        for _ in range(ROUNDS):
            before = process(pid)["cpu_s"]
            await asyncio.gather(*(one() for _ in range(STREAMS)))
            costs.append(1e6 * (process(pid)["cpu_s"] - before) / (STREAMS * TOKENS))
    server.close()
    return costs


def main() -> None:
    port, upstream_port = free_port(), free_port()
    gateway = subprocess.Popen(
        [sys.executable, "-m", "softmaxx.gateway", "--port", str(port),
         "--upstream", f"http://127.0.0.1:{upstream_port}/v1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        start = time.time()
        costs = asyncio.run(measure(port, upstream_port, gateway.pid))
    finally:
        gateway.terminate()
        gateway.wait(30)
    print(f"{statistics.median(costs):.0f} microseconds of CPU per streamed token "
          f"({min(costs):.0f} to {max(costs):.0f} over {ROUNDS} rounds, {time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
