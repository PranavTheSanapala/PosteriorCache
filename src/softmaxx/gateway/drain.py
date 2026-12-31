"""Graceful drain: take a gateway out of rotation without dropping requests.

A plain shutdown has two holes. The process stops accepting connections the
moment it gets SIGTERM, but load balancers keep sending to it until their next
readiness check, so those requests are refused. And it then waits without limit
for open streams, so one long generation can outlast the orchestrator's grace
period; the SIGKILL that follows skips the final cache snapshot and ledger save.

:func:`serve` closes both:

1. SIGTERM flips ``/readyz`` to 503 while the server keeps accepting for
   ``drain_delay`` seconds. Replies carry ``Connection: close`` so clients with
   keep-alive connections move to another gateway.
2. The listener then closes and requests in flight get ``drain_timeout``
   seconds to finish before they are cut off.
3. The app's shutdown hooks run (snapshot, batches, ledger).

Ctrl-C (SIGINT), or a second signal, skips the delay. Keep ``drain_delay +
drain_timeout`` a few seconds below the orchestrator's grace period.
"""

from __future__ import annotations

import asyncio
import signal
from typing import Any

PROBE_PATHS = frozenset({"/healthz", "/readyz", "/metrics", "/stats", "/dashboard"})

# How long an idle connection stays open. Longer than clients and load balancers
# keep theirs (httpx and so the OpenAI SDK 5 s, AWS 60 s), so that they close it
# first: a request sent just as the server hangs up is lost. uvicorn's own is 5 s.
KEEP_ALIVE_S = 75


class DrainState:
    """Whether this gateway wants new traffic, and how much it still holds."""

    def __init__(self) -> None:
        self.draining = False
        self.in_flight = 0
        self.served_while_draining = 0

    def begin(self) -> None:
        self.draining = True

    def stats(self) -> dict[str, Any]:
        return {
            "draining": self.draining,
            "in_flight": self.in_flight,
            "served_while_draining": self.served_while_draining,
        }


class DrainMiddleware:
    """Counts requests until their last body byte (streams included) and asks
    clients to reconnect elsewhere while draining. Probes are not counted."""

    def __init__(self, app, state: DrainState) -> None:
        self.app, self.state = app, state

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["path"] in PROBE_PATHS:
            await self.app(scope, receive, send)
            return
        state = self.state

        async def send_draining(message) -> None:
            if message["type"] == "http.response.start" and state.draining:
                headers = [*message.get("headers", ()), (b"connection", b"close")]
                message = {**message, "headers": headers}
            await send(message)

        state.in_flight += 1
        state.served_while_draining += state.draining
        try:
            await self.app(scope, receive, send_draining)
        finally:
            state.in_flight -= 1


def make_server(app, *, drain_delay: float = 0.0, drain_timeout: int | None = 20, **config):
    """A uvicorn server that drains ``app`` (from ``create_app``) on SIGTERM.
    ``drain_timeout=None`` waits for open requests forever."""
    import uvicorn

    if drain_delay < 0:
        raise ValueError("drain_delay must be >= 0")
    if drain_timeout is not None and drain_timeout < 1:
        raise ValueError("drain_timeout must be >= 1 second, or None")
    state: DrainState = app.state.drain

    class DrainingServer(uvicorn.Server):
        loop: asyncio.AbstractEventLoop | None = None

        async def serve(self, sockets=None) -> None:
            self.loop = asyncio.get_running_loop()
            await super().serve(sockets)

        def handle_exit(self, sig, frame) -> None:
            first = not state.draining
            state.begin()
            if first and drain_delay > 0 and sig != signal.SIGINT and self.loop is not None:
                # Runs inside a signal handler: hand the timer to the loop.
                self.loop.call_soon_threadsafe(
                    self.loop.call_later, drain_delay, self._stop_accepting, sig
                )
                return
            super().handle_exit(sig, frame)

        def _stop_accepting(self, sig) -> None:
            if not self.should_exit:  # a second signal may have got here first
                super().handle_exit(sig, None)

    config.setdefault("timeout_keep_alive", KEEP_ALIVE_S)
    return DrainingServer(uvicorn.Config(app, timeout_graceful_shutdown=drain_timeout, **config))


def serve(app, **kwargs) -> None:
    """Run ``app`` until it is told to stop; see :func:`make_server`."""
    try:
        make_server(app, **kwargs).run()
    except KeyboardInterrupt:  # uvicorn re-raises SIGINT after a clean shutdown
        pass
