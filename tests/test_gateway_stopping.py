"""Calls to a model server end when the client that wanted the answer leaves."""

import asyncio

import anyio
import pytest

from softmaxx.gateway.backends import OpenAICompatibleBackend
from softmaxx.gateway.cascade import CascadeBackend
from softmaxx.gateway.hedging import HedgePolicy
from softmaxx.gateway.router import ReplicaRouter

BODY = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class SilentServer:
    """Takes a request and never answers it."""

    def __init__(self):
        self.calls = self.open = 0
        self.changed = asyncio.Condition()

    async def note(self, change):
        async with self.changed:
            self.calls += max(change, 0)
            self.open += change
            self.changed.notify_all()

    async def handle(self, reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        await self.note(+1)
        try:
            while await reader.read(4096):
                pass
        except ConnectionError:
            pass
        await self.note(-1)
        writer.close()

    async def until(self, condition):
        async with self.changed:
            await asyncio.wait_for(self.changed.wait_for(condition), 5)


def cascade(url):
    return CascadeBackend(
        OpenAICompatibleBackend(url), OpenAICompatibleBackend(url), alias=None, policy="cascade", min_logprob=-1.0
    )


def hedged(url):
    return ReplicaRouter([OpenAICompatibleBackend(url), OpenAICompatibleBackend(url)], hedge=HedgePolicy())


@pytest.mark.parametrize("make", [OpenAICompatibleBackend, cascade, hedged])
def test_no_call_is_left_open_when_the_client_leaves(make):
    async def main():
        silent = SilentServer()
        server = await asyncio.start_server(silent.handle, "127.0.0.1", 0)
        backend = make(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1")
        # A cancel scope is what Starlette uses, and it cancels over and over.
        async with anyio.create_task_group() as request:
            request.start_soon(backend.complete, BODY)
            await silent.until(lambda: silent.calls)
            request.cancel_scope.cancel()
        await silent.until(lambda: not silent.open)
        server.close()

    asyncio.run(main())
