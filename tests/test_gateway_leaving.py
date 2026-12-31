"""Clients that leave at awkward moments: while they wait in line, or before the
first word. Whatever was set aside for them has to be given back."""

import asyncio
import gc
import json

import pytest
from settling import settle

from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.scheduler import DeadlineScheduler

QUESTION = [{"role": "user", "content": "hi"}]
CHAT = ("/v1/chat/completions", {"messages": QUESTION, "temperature": 1})
APIS = [
    CHAT,
    ("/v1/messages", {"messages": QUESTION, "temperature": 1, "max_tokens": 9}),
    ("/v1/responses", {"input": "hi", "temperature": 1}),
    ("/v1/completions", {"prompt": "hi", "temperature": 1}),
]


class Gated(MockBackend):
    """Streams stop before their first chunk until ``gate`` opens."""

    def __init__(self):
        super().__init__(time_scale=0)
        self.gate = asyncio.Event()
        self.running = 0

    async def stream(self, body):
        self.running += 1
        try:
            await self.gate.wait()
            async for chunk in super().stream(body):
                yield chunk
        finally:
            self.running -= 1


class Client:
    """One streamed request, spoken to the ASGI app directly."""

    def __init__(self, app, path, body, reads=True):
        self.gone = asyncio.Event()
        self.sent = []
        self.asked = False
        raw = json.dumps({"model": "m", "stream": True} | body).encode()

        async def receive():
            if not self.asked:
                self.asked = True
                return {"type": "http.request", "body": raw, "more_body": False}
            await self.gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            self.sent.append(message)
            if not reads and message.get("body"):
                await asyncio.Event().wait()  # its connection is full

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
            "root_path": "", "headers": [(b"content-type", b"application/json")],
            "server": ("gw", 80), "client": ("test", 1),
        }
        self.task = asyncio.create_task(app(scope, receive, send))


@pytest.mark.parametrize("path,body", APIS)
def test_leaving_the_queue_gives_the_slot_back(path, body):
    async def main():
        backend, scheduler = Gated(), DeadlineScheduler(max_concurrency=1)
        app = create_app(backend, scheduler=scheduler)
        first = Client(app, *CHAT)
        await settle()
        waiting = Client(app, path, body)
        await settle()
        assert (scheduler.active, scheduler.queue_depth) == (1, 1)
        waiting.gone.set()
        backend.gate.set()
        await asyncio.gather(first.task, waiting.task)
        assert (backend.running, scheduler.active) == (0, 0)

    asyncio.run(main())


@pytest.mark.parametrize("path,body", APIS)
def test_leaving_while_a_chunk_is_sent_gives_the_slot_back_at_once(path, body):
    """At once: not when the garbage collector finds the abandoned stream."""

    async def main():
        backend, scheduler = Gated(), DeadlineScheduler(max_concurrency=1)
        backend.gate.set()
        client = Client(create_app(backend, scheduler=scheduler), path, body, reads=False)
        await settle()
        assert (backend.running, scheduler.active) == (1, 1)
        client.gone.set()
        await client.task
        assert (backend.running, scheduler.active) == (0, 0)

    gc.disable()
    try:
        asyncio.run(main())
    finally:
        gc.enable()


@pytest.mark.parametrize("path,body", APIS)
@pytest.mark.parametrize("temperature", [0, 1])  # a call others may join, a private one
def test_leaving_before_the_first_word_stops_the_call_quietly(path, body, temperature):
    async def main():
        backend, scheduler = Gated(), DeadlineScheduler(max_concurrency=1)
        app = create_app(backend, scheduler=scheduler, orphan_policy="cancel")
        client = Client(app, path, body | {"temperature": temperature})
        await settle()
        assert backend.running == 1
        client.gone.set()
        await client.task  # used to raise: "No response returned"
        await settle()
        assert client.sent == []
        assert (backend.running, scheduler.active) == (0, 0)

    asyncio.run(main())


def test_leaving_while_still_sending_is_not_a_crash():
    async def main():
        app = create_app(MockBackend(time_scale=0))
        client = Client(app, *CHAT)
        client.asked = True  # so the body never comes
        client.gone.set()
        await client.task

    asyncio.run(main())
