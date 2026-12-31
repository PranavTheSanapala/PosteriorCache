"""Soak test: mixed traffic against misbehaving model servers, for as long as you like.

Starts two stand-in model servers that fail in the ways real ones do (errors,
refusals, silence, connections cut before or during the answer, broken JSON),
a real ``softmaxx-gateway`` process in front of them, and clients that use every
API, repeat questions, come in bursts, and leave: while they wait in line, before
the first word, in the middle of an answer.

Every answer names the question it belongs to, so a mix-up is noticed. Every
ten seconds the gateway's memory, open files and queue are written down. At the
end all clients stop, and after a pause nothing may be left over: no slot held,
no request open, no call still running on a model server.

    python benchmarks/soak.py --minutes 60 --out soak.jsonl

Exits with 1 and says why if anything is wrong. Linux only (reads /proc),
Python 3.11 or later.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time

# How a model server treats a call, and how often. The rest get an answer.
FAULTS = {
    "error_500": 0.02,
    "refuse_429": 0.01,
    "close_early": 0.02,  # connection closed instead of a reply
    "cut": 0.02,  # connection closed in the middle of the answer
    "bad_json": 0.01,
    "silent": 0.01,  # reads the request and never says a word
    "slow": 0.03,
}
WORDS = 20
PACE_S = 0.005  # between the words of a streamed answer
SILENCE_S = 10  # --upstream-timeout of the gateway
CONCURRENCY = 16  # its --max-concurrency
STUCK_S = 90  # no request may take longer: queue, three attempts, and room to spare


def tag(question: str) -> str:
    return hashlib.sha256(question.encode()).hexdigest()[:12]


# --- the model server -------------------------------------------------------


class ModelServer:
    """Just enough HTTP/1.1 to be able to break it at any byte."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.open_calls = 0
        self.seen: collections.Counter[str] = collections.Counter()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while await self.one(reader, writer):
                pass
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def one(self, reader, writer) -> bool:
        head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
        method, path, _ = head[0].split(" ")
        headers = {k.lower(): v.strip() for k, v in (h.split(":", 1) for h in head[1:] if h)}
        raw = await reader.readexactly(int(headers.get("content-length", 0)))
        if path == "/open":
            return self.reply(writer, {"open_calls": self.open_calls, "seen": self.seen})
        if method == "GET":
            return self.reply(writer, {"object": "list", "data": [{"id": "soak", "object": "model"}]})
        body = json.loads(raw)
        if path.endswith("/tokenize"):
            return self.reply(writer, {"error": "no such endpoint"}, 404)
        self.open_calls += 1
        # A reader that hits the end means the gateway hung up.
        gone = asyncio.ensure_future(reader.read(1))
        answer = asyncio.ensure_future(self.answer(path, body, writer))
        try:
            await asyncio.wait({gone, answer}, return_when=asyncio.FIRST_COMPLETED)
            if not answer.done():
                self.seen["hung_up_on"] += 1
                return False
            return answer.result()
        finally:
            self.open_calls -= 1
            for task in (gone, answer):
                task.cancel()
            await asyncio.gather(gone, answer, return_exceptions=True)

    async def answer(self, path: str, body: dict, writer) -> bool:
        roll, fault = self.rng.random(), "none"
        for name, share in FAULTS.items():
            roll -= share
            if roll < 0:
                fault = name
                break
        self.seen[fault] += 1
        if fault == "close_early":
            return False
        if fault == "silent":
            await asyncio.sleep(3600)
        if fault == "error_500":
            return self.reply(writer, {"error": {"message": "out of memory"}}, 500)
        if fault == "refuse_429":
            return self.reply(writer, {"error": {"message": "busy"}}, 429)
        if fault == "bad_json":
            return self.reply(writer, b'{"id": "x", "choi')
        await asyncio.sleep(self.rng.uniform(2, 5) if fault == "slow" else self.rng.uniform(0.02, 0.2))

        if path.endswith("/embeddings"):
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            data = [{"object": "embedding", "index": i, "embedding": [len(t), *range(255)]}
                    for i, t in enumerate(texts)]
            return self.reply(writer, {"object": "list", "model": "soak", "data": data,
                                       "usage": {"prompt_tokens": 5, "total_tokens": 5}})
        raw = path.endswith("/completions") and not path.endswith("/chat/completions")
        question = body["prompt"] if raw else last_text(body["messages"])
        words = [tag(question), *(f" word{i}" for i in range(WORDS))]
        usage = {"prompt_tokens": 50, "completion_tokens": len(words), "total_tokens": 50 + len(words)}
        top = {"id": "x", "created": 1, "model": "soak"}
        if not body.get("stream"):
            text = "".join(words)
            part = {"text": text} if raw else {"message": {"role": "assistant", "content": text}}
            reply = json.dumps({**top, "object": "text_completion" if raw else "chat.completion", "usage": usage,
                                "choices": [{"index": 0, "finish_reason": "stop", **part}]}).encode()
            if fault == "cut":
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
                             b"content-length: %d\r\n\r\n" % len(reply) + reply[: len(reply) // 2])
                return False
            return self.reply(writer, reply)

        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")

        async def event(data: str) -> None:
            line = f"data: {data}\n\n".encode()
            writer.write(b"%x\r\n%s\r\n" % (len(line), line))
            await writer.drain()

        for i, word in enumerate(words):
            if fault == "cut" and i == WORDS // 2:
                return False
            part = {"text": word} if raw else {"delta": {"role": "assistant", "content": word}}
            await event(json.dumps({**top, "object": "chat.completion.chunk",
                                    "choices": [{"index": 0, "finish_reason": None, **part}]}))
            await asyncio.sleep(PACE_S)
        part = {"text": ""} if raw else {"delta": {}}
        await event(json.dumps({**top, "choices": [{"index": 0, "finish_reason": "stop", **part}]}))
        await event(json.dumps({**top, "choices": [], "usage": usage}))
        await event("[DONE]")
        writer.write(b"0\r\n\r\n")
        return True

    def reply(self, writer, body: dict | bytes, status: int = 200) -> bool:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        writer.write(b"HTTP/1.1 %d X\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n"
                     % (status, len(raw)) + raw)
        return True


def last_text(messages: list[dict]) -> str:
    content = messages[-1]["content"]
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content)


async def serve(port: int) -> None:
    server = await asyncio.start_server(ModelServer(port).handle, "127.0.0.1", port, limit=2**20)
    async with server:
        await server.serve_forever()


# --- the clients ------------------------------------------------------------


class Wrong(Exception):
    """The gateway did something it must never do."""


class Clients:
    """Each method is one kind of client; it returns how the request ended."""

    def __init__(self, base: str, rng: random.Random) -> None:
        import httpx

        self.rng = rng
        self.http = httpx.AsyncClient(
            base_url=base, timeout=None, limits=httpx.Limits(max_connections=None, max_keepalive_connections=50)
        )
        self.asked = 0

    def question(self) -> str:
        """A third are popular questions that come back, the rest are new."""
        self.asked += 1
        if self.rng.random() < 0.33:
            return f"popular question {int(self.rng.paretovariate(0.8)) % 3000}"
        return f"new question {self.asked}"

    def chat(self, **extra) -> tuple[str, dict]:
        q = self.question()
        system = "You are a helpful assistant for the customers of a shop. " * 20
        body = {"model": "soak", "max_tokens": 64, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": q}], **extra}
        body["temperature"] = 0 if self.rng.random() < 0.7 else 1
        return q, body

    async def post(self, path: str, body: dict, read) -> str:
        r = await self.http.post(path, json=body)
        if r.status_code != 200:
            if r.status_code not in (429, 500, 502, 503, 504) or not r.text.startswith("{"):
                raise Wrong(f"{path}: status {r.status_code}: {r.text[:200]}")
            return f"error_{r.status_code}"
        return read(r.json()) or "ok"

    @staticmethod
    def check(question: str, text: str) -> None:
        if not text.startswith(tag(question)) or not text.endswith(f"word{WORDS - 1}"):
            raise Wrong(f"wrong answer to {question!r}: {text[:80]!r}")

    async def plain(self) -> str:
        q, body = self.chat()
        return await self.post("/v1/chat/completions", body,
                               lambda r: self.check(q, r["choices"][0]["message"]["content"]))

    async def completion(self) -> str:
        q = self.question()
        return await self.post("/v1/completions", {"model": "soak", "prompt": q, "temperature": 0},
                               lambda r: self.check(q, r["choices"][0]["text"]))

    async def messages(self) -> str:
        q = self.question()
        body = {"model": "soak", "max_tokens": 64, "temperature": 0, "messages": [{"role": "user", "content": q}]}
        return await self.post("/v1/messages", body, lambda r: self.check(q, r["content"][0]["text"]))

    async def conversation(self) -> str:
        """Two turns over the Responses API, which stores them."""
        previous: list[str] = []

        for _ in range(2):
            q = self.question()

            def read(r: dict, q: str = q) -> None:
                self.check(q, r["output"][-1]["content"][0]["text"])
                previous.append(r["id"])

            body = {"model": "soak", "input": q} | ({"previous_response_id": previous[-1]} if previous else {})
            ended = await self.post("/v1/responses", body, read)
            if ended != "ok":
                return ended
        return "ok"

    async def embeddings(self) -> str:
        texts = [self.question() for _ in range(4)]

        def read(r: dict) -> None:
            if [d["embedding"][0] for d in r["data"]] != [len(t) for t in texts]:
                raise Wrong("embeddings came back in another order")

        return await self.post("/v1/embeddings", {"model": "soak", "input": texts}, read)

    async def stream(self, leave_after: int | None = None) -> str:
        q, body = self.chat(stream=True)
        text, finished, done = "", False, False
        async with self.http.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                await r.aread()
                return f"error_{r.status_code}"
            n = 0
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    done = True
                    continue
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    return "error_in_stream"
                for choice in chunk["choices"]:
                    text += choice["delta"].get("content") or ""
                    finished |= choice["finish_reason"] is not None
                n += 1
                if n == leave_after:
                    return "left"
        if not (finished and done):
            raise Wrong(f"a stream stopped without an error after {text[-20:]!r}")
        self.check(q, text)
        return "ok"

    async def stream_and_leave(self) -> str:
        return await self.stream(leave_after=self.rng.randint(1, WORDS))

    async def impatient(self) -> str:
        """Leaves after a moment, whatever the gateway is doing by then."""
        try:
            async with asyncio.timeout(self.rng.uniform(0.001, 0.3)):
                return await (self.stream() if self.rng.random() < 0.7 else self.plain())
        except TimeoutError:
            return "left"

    async def batch(self) -> str:
        """Upload five lines, wait for the batch, read it, delete the files."""
        lines = []
        for i in range(5):
            q, body = self.chat()
            lines.append({"custom_id": f"{i} {tag(q)}", "method": "POST", "url": "/v1/chat/completions", "body": body})
        upload = await self.http.post("/v1/files", data={"purpose": "batch"},
                                      files={"file": ("in.jsonl", "\n".join(map(json.dumps, lines)))})
        job = (await self.http.post("/v1/batches", json={
            "input_file_id": upload.json()["id"], "endpoint": "/v1/chat/completions", "completion_window": "24h",
        })).json()
        while job["status"] in ("validating", "in_progress", "finalizing"):
            await asyncio.sleep(0.5)
            job = (await self.http.get(f"/v1/batches/{job['id']}")).json()
        if job["status"] != "completed":
            raise Wrong(f"batch ended as {job['status']}")
        if job.get("output_file_id"):
            out = (await self.http.get(f"/v1/files/{job['output_file_id']}/content")).text
            for line in map(json.loads, out.splitlines()):
                text = line["response"]["body"]["choices"][0]["message"]["content"]
                if not text.startswith(line["custom_id"].split()[1]):
                    raise Wrong("batch line with another line's answer")
        for name in ("input_file_id", "output_file_id", "error_file_id"):
            if job.get(name):
                await self.http.delete(f"/v1/files/{job[name]}")
        return "ok" if not job["request_counts"]["failed"] else "some_lines_failed"

    KINDS = {"plain": 22, "stream": 25, "stream_and_leave": 12, "impatient": 15, "completion": 6,
             "messages": 7, "conversation": 5, "embeddings": 7.8, "batch": 0.2}


# --- watching the gateway ---------------------------------------------------


def process(pid: int) -> dict:
    with open(f"/proc/{pid}/status") as f:
        rss_kb = next(int(line.split()[1]) for line in f if line.startswith("VmRSS"))
    with open(f"/proc/{pid}/stat") as f:
        fields = f.read().rsplit(")", 1)[1].split()
    cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    return {"rss_mb": round(rss_kb / 1024, 1), "files": len(os.listdir(f"/proc/{pid}/fd")), "cpu_s": round(cpu, 2)}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def growth(samples: list[dict]) -> float:
    """MB per hour over the second half, when the caches are full (least squares)."""
    late = samples[len(samples) // 2:]
    if len(late) < 3:
        return 0.0
    xs, ys = [s["t"] / 3600 for s in late], [s["rss_mb"] for s in late]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)


async def soak(args, gateway: subprocess.Popen, base: str, servers: list[str], out) -> list[str]:
    import httpx

    rng = random.Random(args.seed)
    clients = Clients(base, rng)
    ended: collections.Counter[str] = collections.Counter()
    problems: collections.Counter[str] = collections.Counter()
    running: set[asyncio.Task] = set()
    samples: list[dict] = []
    ops = httpx.AsyncClient(timeout=30)

    async def stats() -> dict:
        s = (await ops.get(f"{base}/stats")).json()
        calls = [(await ops.get(f"{u}/open")).json() for u in servers]
        return {"active": s["scheduler"]["active"], "queue": s["scheduler"]["queue_depth"],
                "open_requests": s["drain"]["in_flight"],
                "upstream_calls": sum(c["open_calls"] for c in calls), "stats": s, "servers": calls}

    async def one(kind: str) -> None:
        try:
            async with asyncio.timeout(STUCK_S * (5 if kind == "batch" else 1)):
                ended[f"{kind}: {await getattr(clients, kind)()}"] += 1
        except TimeoutError:
            problems[f"{kind}: stuck for {STUCK_S} s"] += 1
        except Wrong as exc:
            problems[f"{kind}: {exc}"] += 1
        except httpx.TransportError as exc:
            problems[f"{kind}: gateway dropped the connection ({type(exc).__name__})"] += 1

    for _ in range(100):
        try:
            idle = process(gateway.pid) | await stats()
            break
        except httpx.TransportError:
            await asyncio.sleep(0.2)
    else:
        raise SystemExit("the gateway did not start")

    start = time.monotonic()
    kinds, weights = list(Clients.KINDS), list(Clients.KINDS.values())
    due, next_sample = 0.0, args.every
    while (t := time.monotonic() - start) < args.minutes * 60:
        burst = t % 60 < 5  # so that requests queue, and are left there
        while due <= t:
            due += rng.expovariate(args.rate * (4 if burst else 1))
            task = asyncio.create_task(one(rng.choices(kinds, weights)[0]))
            running.add(task)
            task.add_done_callback(running.discard)
        if t >= next_sample:
            next_sample += args.every
            now = await stats()
            sample = {"t": round(t), **process(gateway.pid), "clients": len(running), "asked": clients.asked,
                      **{k: now[k] for k in ("active", "queue", "open_requests", "upstream_calls")}}
            samples.append(sample)
            out.write(json.dumps(sample) + "\n")
            out.flush()
        await asyncio.sleep(max(0.0, min(due - (time.monotonic() - start), 0.05)))

    await asyncio.gather(*running)
    await clients.http.aclose()
    # Calls run on without their clients, for the cache: at most this long.
    for _ in range(3 * SILENCE_S + 5):
        after = process(gateway.pid) | await stats()
        if not (after["active"] or after["upstream_calls"]):
            break
        await asyncio.sleep(1)

    found = [f"{n}x {what}" for what, n in problems.most_common(20)]
    for name, what in (("active", "slots still held"), ("queue", "requests still queued"),
                       ("upstream_calls", "calls still open on the model servers")):
        if after[name]:
            found.append(f"{after[name]} {what}")
    if after["open_requests"] > idle["open_requests"]:
        found.append(f"{after['open_requests'] - idle['open_requests']} requests never finished in the gateway")
    with open(f"{args.out}.log") as log:
        crashes = sum(line.startswith("Traceback") for line in log)
    if crashes:
        found.append(f"{crashes} tracebacks in the gateway's log ({args.out}.log)")
    if gateway.poll() is not None:
        found.append(f"the gateway exited with {gateway.returncode}")
    summary = {
        "minutes": args.minutes, "requests": sum(ended.values()) + sum(problems.values()),
        "ended": dict(sorted(ended.items())), "idle": {k: idle[k] for k in ("rss_mb", "files")},
        "after": {k: after[k] for k in ("rss_mb", "files", "cpu_s", "active", "queue", "upstream_calls")},
        "rss_mb_per_hour_second_half": round(growth(samples), 1),
        "peak_files": max((s["files"] for s in samples), default=0),
        "servers": after["servers"], "problems": found, "stats": after["stats"],
    }
    out.write(json.dumps(summary) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "stats"}, indent=1))
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--rate", type=float, default=60, help="requests per second between the bursts")
    p.add_argument("--every", type=float, default=10, help="seconds between two looks at the gateway")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="soak.jsonl")
    p.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.serve:
        asyncio.run(serve(args.serve))
        return
    ports = [free_port() for _ in range(3)]
    servers = [f"http://127.0.0.1:{port}" for port in ports[1:]]
    children = [subprocess.Popen([sys.executable, __file__, "--serve", str(port)]) for port in ports[1:]]
    with tempfile.TemporaryDirectory() as tmp, open(args.out, "w") as out, open(f"{args.out}.log", "w") as log:
        gateway = subprocess.Popen([
            sys.executable, "-m", "softmaxx.gateway", "--port", str(ports[0]),
            "--upstream", ",".join(f"{s}/v1" for s in servers), "--upstream-timeout", str(SILENCE_S),
            "--max-concurrency", str(CONCURRENCY), "--max-queue", "200", "--hedge-quantile", "0.95",
            "--orphan-policy", "posterior", "--max-entries", "2000", "--embedding-cache-size", "2000",
            "--response-store-size", "500", "--usage-ledger", f"{tmp}/ledger", "--cache-snapshot", f"{tmp}/cache",
            "--snapshot-interval", "60", "--batch-state-dir", f"{tmp}/batches",
        ], stdout=log, stderr=subprocess.STDOUT)
        children.append(gateway)
        try:
            found = asyncio.run(soak(args, gateway, f"http://127.0.0.1:{ports[0]}", servers, out))
        finally:
            for child in children:
                child.terminate()
            for child in children:
                child.wait(30)
    if found:
        sys.exit("\n".join(["", "Something is wrong:", *found]))


if __name__ == "__main__":
    main()
