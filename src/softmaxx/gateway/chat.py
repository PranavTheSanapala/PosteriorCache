"""Serving chat requests: caches first, then an identical call already in
flight, then the model server, streamed or not.

Every chat API ends up here. The other ones are translated to a chat request
first and the answer translated back (:mod:`.routes.inner`)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import anyio
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .backends import ChatResponse, prompt_tokens
from .cascade import current_category
from .completions import is_completion
from .core import Gateway
from .costroute import current_deadline
from .errors import UPSTREAM_ERRORS, UpstreamStreamingResponse
from .http_common import CATEGORY_HEADER, chat_request, reply_headers
from .lint import lint_request
from .metrics import LatencyHistogram
from .response_cache import is_cacheable
from .scheduler import Claim, Ticket
from .streaming import DONE, StreamAccumulator, StreamFanout, closing, response_to_chunks, sse
from .usage import partial_usage, served_response, served_usage, usage_headers, wants_usage


async def _aiter(items):
    for item in items:
        yield item


async def _replay(pending):
    """Chunks of a response that is still being computed."""
    for chunk in response_to_chunks(await pending):
        yield chunk


def streamed_usage(body: dict, acc: StreamAccumulator) -> dict[str, Any]:
    """What a streamed call used: the server's own count, else an estimate."""
    return acc.usage or partial_usage(
        prompt_tokens(body), acc.generated_text(), acc.logprob_count or None, acc.spoken_tokens()
    )


class ChatService:
    """Answers chat requests for one :class:`~.core.Gateway`, sharing one
    upstream call between identical requests that arrive while it runs."""

    def __init__(
        self,
        gw: Gateway,
        coalesce_streams: bool = True,
        honest_usage: bool = True,
        orphan_policy: str = "finish",
        orphan_min_reuse: float = 0.5,
    ) -> None:
        self.gw = gw
        self.coalesce_streams = coalesce_streams
        self.honest_usage = honest_usage
        self.orphan_policy = orphan_policy
        self.orphan_min_reuse = orphan_min_reuse
        # key -> the shared upstream call and its place in the scheduler queue
        self.inflight: dict[str, tuple[asyncio.Task[ChatResponse], Ticket | None]] = {}
        self.stream_inflight: dict[str, tuple[StreamFanout, Ticket | None]] = {}

    async def answer(self, request: Request) -> Response:
        """The reply to a chat request, or to one of another API re-addressed
        as one. Refusals are raised, for the app's error handlers."""
        try:
            return await self._answer(request)
        except UPSTREAM_ERRORS as exc:  # a stream's errors surface later, in its response
            return self.gw.upstream_failed(exc)

    def would_join(self, key: str, stream: bool) -> bool:
        """Whether a request sent now would share a call already in flight."""
        return (key in self.inflight or key in self.stream_inflight) and (self.coalesce_streams or not stream)

    async def _answer(self, request: Request) -> JSONResponse | StreamingResponse:
        gw = self.gw
        gw.begin(request)
        gw.metrics.by_priority[request.state.priority] += 1
        if gw.tenants is not None:
            request.state.tenant = gw.tenants.identify(request.headers)
            if not getattr(request.state, "admitted", False):
                gw.tenants.admit(request.state.tenant)
        body = await chat_request(request)
        current_category.set(request.headers.get(CATEGORY_HEADER, "default"))
        budget = gw.budget_for(request)
        # On time.monotonic, the replica router's default clock (cost_slo routing).
        current_deadline.set(None if budget is None else time.monotonic() + budget)
        body = await gw.with_pdf_text(body, request)  # its time counts towards the deadline
        gw.metrics.requests += 1
        lint_count = len(lint_request(body))
        gw.metrics.lint_findings += lint_count
        if body.get("stream"):
            return await self._stream(body, request)
        if not is_cacheable(body):
            gw.check_budget(request)
            return self.reply(await gw.call_backend(body, request), "bypass", request)

        category = request.headers.get(CATEGORY_HEADER, "default")
        key, namespace = gw.cache_key(body, request)
        owner = gw.owner_of(request)
        cc = gw.directives(request)
        found = await gw.lookup(key, category, owner, cc)
        if found is not None:
            return self.reply(found[0], "hit", request, age=found[1])
        if gw.semantic is not None and cc.semantic_lookup and not is_completion(body):
            near = await gw.semantic.lookup(body, namespace)
            if near is not None:
                return self.reply(near[0], "semantic", request)

        pending = self.inflight.get(key)
        if pending is not None and gw.joinable(pending[1]):
            return await self._shared_reply(pending[0], gw.join(pending[1], request), False, request)
        shared = self.stream_inflight.get(key)
        if shared is not None and gw.joinable(shared[1]):
            fanout, claim = shared[0], gw.join(shared[1], request)
            if claim is not None:
                await claim.wait()
            pays = claim is not None and claim.pays
            return self.reply(await fanout.result(), "miss" if pays else "coalesced", request)

        gw.check_budget(request)
        claim = gw.enqueue(request, body)
        ticket = None if claim is None else claim.ticket

        def finish(done: asyncio.Task[ChatResponse]) -> None:
            if key in self.inflight and self.inflight[key][0] is done:
                del self.inflight[key]
            if not done.cancelled() and done.exception() is None:
                gw.store(key, body, done.result(), category, owner, namespace, cc)

        # A task of its own: if this request is cancelled (a timeout around
        # it, say), the requests that joined the call still get the answer.
        call = asyncio.create_task(
            gw.run_shared(lambda: gw.timed(gw.backend.complete, body), ticket)
        )
        self.inflight[key] = (call, ticket)
        call.add_done_callback(finish)
        return await self._shared_reply(call, claim, True, request)

    async def _shared_reply(
        self, call: asyncio.Task[ChatResponse], claim: Claim | None, first: bool, request: Request
    ) -> JSONResponse:
        """Answer from a call other requests may share. The request that
        started it pays, unless it was shed: then the next one in line does."""
        gw = self.gw

        def pays() -> bool:
            return first if claim is None else claim.pays

        try:
            if claim is not None:
                await claim.wait()
            response = await asyncio.shield(call)
        except asyncio.CancelledError:
            call.add_done_callback(lambda done: pays() and gw.bill_cancelled(request, done))
            raise
        return self.reply(response, "miss" if pays() else "coalesced", request)

    def reply(
        self, response: ChatResponse, outcome: str, request: Request | None = None,
        age: float | None = None,
    ) -> JSONResponse:
        gw = self.gw
        gw.metrics.by_outcome[outcome] += 1
        gw.charge(request, outcome, response.get("usage"), response.get("model"))
        if outcome in ("hit", "semantic", "coalesced"):
            gw.metrics.saved_tokens += response.get("usage", {}).get("total_tokens", 0)
        headers = reply_headers(outcome, age)
        if self.honest_usage and response.get("usage") is not None:
            headers |= usage_headers(response["usage"], outcome)
            response = served_response(response, outcome, gw.metrics.dollars_per_mtok)
        return JSONResponse(response, headers=headers)

    async def _stream(self, body: dict, request: Request) -> StreamingResponse:
        gw = self.gw
        if not is_cacheable(body):
            gw.check_budget(request)
            release = await gw.open_slot(body, request)

            def bill_partial(acc: StreamAccumulator) -> None:
                # the upstream stops with the client: bill what it generated
                usage = streamed_usage(body, acc)
                gw.bill_aborted(request, "bypass", usage, acc.meta.get("model") or body.get("model"))

            return self.stream_reply(
                gw.backend.stream(body), "bypass", body, from_backend=True, release=release,
                request=request, on_abort=bill_partial,
            )
        category = request.headers.get(CATEGORY_HEADER, "default")
        key, namespace = gw.cache_key(body, request)
        owner = gw.owner_of(request)
        cc = gw.directives(request)
        found = await gw.lookup(key, category, owner, cc)
        if found is not None:
            return self.stream_reply(
                response_to_chunks(found[0]), "hit", body, request=request, age=found[1]
            )
        if gw.semantic is not None and cc.semantic_lookup and not is_completion(body):
            near = await gw.semantic.lookup(body, namespace)
            if near is not None:
                return self.stream_reply(response_to_chunks(near[0]), "semantic", body, request=request)

        if self.coalesce_streams:
            shared = self.stream_inflight.get(key)
            if shared is not None and gw.joinable(shared[1]):
                return await self._fanout_reply(
                    shared[0], gw.join(shared[1], request), False, body, request
                )
            pending = self.inflight.get(key)
            if pending is not None and gw.joinable(pending[1]):
                call, claim = pending[0], gw.join(pending[1], request)
                if claim is not None:  # shed with a 429 before any bytes are sent
                    await claim.wait()
                pays = claim is not None and claim.pays
                return self.stream_reply(
                    _replay(asyncio.shield(call)), "miss" if pays else "coalesced", body,
                    request=request,
                    on_abort=lambda _acc: pays and call.add_done_callback(
                        lambda done: gw.bill_cancelled(request, done)
                    ),
                )

        gw.check_budget(request)
        claim = gw.enqueue(request, body)
        ticket = None if claim is None else claim.ticket
        start = time.perf_counter()

        async def upstream():
            nonlocal start
            if ticket is not None:
                await ticket.granted()
            start = time.perf_counter()
            async with closing(gw.backend.stream(body)) as chunks:
                async for chunk in chunks:
                    yield chunk

        def finish(done: StreamFanout) -> None:
            if key in self.stream_inflight and self.stream_inflight[key][0] is done:
                del self.stream_inflight[key]
            if ticket is not None and ticket.state != "started":
                return  # every client was shed while the call was queued
            gw.metrics.backend_calls += 1
            gw.metrics.backend_seconds += time.perf_counter() - start
            if ticket is not None:
                gw.scheduler.release(ticket.priority, ticket.tokens)
            if done.error is None and done.accumulator.complete:
                gw.store(key, body, done.accumulator.response(), category, owner, namespace, cc)

        def keep_orphan(_fanout: StreamFanout) -> bool:
            if self.orphan_policy == "finish":
                run_on = True
            elif self.orphan_policy == "cancel" or cc.no_store:
                run_on = False
            else:
                run_on = gw.cache.model.probability(key, category).mean >= self.orphan_min_reuse
            gw.metrics.orphans["finished" if run_on else "cancelled"] += 1
            return not run_on

        # registered while still queued, so identical requests join it there
        fanout = StreamFanout(upstream(), on_done=finish, on_orphan=keep_orphan)
        if self.coalesce_streams:
            self.stream_inflight[key] = (fanout, ticket)

        return await self._fanout_reply(fanout, claim, True, body, request)

    async def _fanout_reply(
        self, fanout: StreamFanout, claim: Claim | None, first: bool, body: dict, request: Request
    ) -> StreamingResponse:
        """Relay a stream other requests may share, once it has a slot."""
        gw = self.gw

        def bill_on_finish(_acc: StreamAccumulator | None = None) -> None:
            # the shared upstream call runs on (and is cached) without this
            # client, so it owes the full usage once the call finishes, or
            # what was generated if the call was cancelled as an orphan
            def settle(done: StreamFanout) -> None:
                if done.error is None or done.orphaned:
                    usage = streamed_usage(body, done.accumulator)
                    gw.bill_aborted(request, "miss", usage, done.accumulator.meta.get("model"))

            fanout.add_done_callback(settle)

        try:
            if claim is not None:  # shed with a 429 before any bytes are sent
                await claim.wait()
        except asyncio.CancelledError:
            if claim.pays:
                bill_on_finish()
            raise
        pays = first if claim is None else claim.pays
        return self.stream_reply(
            fanout.subscribe(), "miss" if pays else "coalesced", body, request=request,
            on_abort=bill_on_finish if pays else None,
        )

    def stream_reply(self, chunks, outcome: str, body: dict, from_backend: bool = False,
                     on_complete=None, release=lambda: None, request: Request | None = None,
                     age: float | None = None, on_abort=None) -> StreamingResponse:
        """SSE response to ``body`` over an async or plain iterator of chunks.

        ``on_abort(accumulator)`` runs when the client disconnects before the
        end (not when the upstream fails), so backend work is still billed.
        An upstream that fails before its first chunk gets a plain error reply
        and counts as ``upstream_error``, like a request that is not streamed.
        """
        gw = self.gw
        gw.metrics.streams += 1
        start = time.perf_counter()
        source = chunks if hasattr(chunks, "__aiter__") else _aiter(chunks)
        show_usage = wants_usage(body)

        async def events():
            acc = StreamAccumulator()
            model = None
            broke = False
            try:
                while True:
                    try:
                        chunk = await anext(source)
                    except StopAsyncIteration:
                        break
                    except Exception:
                        broke = True
                        raise
                    model = chunk.get("model") or model
                    if not acc.chunks:
                        gw.metrics.by_outcome[outcome] += 1
                        gw.metrics.ttft.setdefault(outcome, LatencyHistogram()).observe(
                            time.perf_counter() - start
                        )
                    acc.add(chunk)
                    if not show_usage and chunk.get("usage") and not chunk.get("choices"):
                        continue  # clients that did not ask read choices[0] of every chunk
                    if self.honest_usage and chunk.get("usage") is not None:
                        chunk = {**chunk, "usage": served_usage(chunk["usage"], outcome, gw.metrics.dollars_per_mtok)}
                    yield sse(chunk)
                yield DONE
            except BaseException:  # client went away or upstream failed
                gw.metrics.streams_aborted += 1
                if on_abort is not None and not broke:
                    # the client left: settle what the backend did for it
                    on_abort(acc)
                raise
            finally:
                if not acc.chunks and not broke:  # left, or empty stream
                    gw.metrics.by_outcome[outcome] += 1
                aclose = getattr(source, "aclose", None)
                if aclose is not None:  # stop the upstream (or leave the fanout) now, not at GC
                    with anyio.CancelScope(shield=True):
                        await aclose()
                if from_backend:
                    gw.metrics.backend_calls += 1
                    gw.metrics.backend_seconds += time.perf_counter() - start
                release()
            if on_complete is not None and acc.complete:
                on_complete(acc.response())
            if outcome in ("hit", "semantic", "coalesced"):
                gw.metrics.saved_tokens += (acc.usage or {}).get("total_tokens", 0)
            usage = streamed_usage(body, acc) if acc.complete else acc.usage
            gw.charge(request, outcome, usage, model)

        return UpstreamStreamingResponse(
            events(),
            refused=gw.upstream_failed,
            broken=lambda exc: sse({"error": gw.upstream_broke(exc)}),
            media_type="text/event-stream",
            headers=reply_headers(outcome, age) | {"Cache-Control": "no-cache"},
        )
