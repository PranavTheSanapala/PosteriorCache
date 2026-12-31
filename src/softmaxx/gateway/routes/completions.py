"""OpenAI's older Completions API, served as chat requests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..backends import answer_count
from ..chat import ChatService
from ..completions import CompletionStream, join_replies, reply_from_chat, split_prompts, to_chat
from ..core import Gateway
from ..errors import BadRequest, UpstreamStreamingResponse
from ..http_common import json_object
from ..streaming import DONE, sse
from ..usage import BILLED_HEADER, SAVED_HEADER
from .inner import ask_chat, passthrough_headers, sse_chunks

PROMPTS_AT_ONCE = 64  # of one /v1/completions request, upstream together


def register_completion_routes(app: FastAPI, gw: Gateway, chat: ChatService) -> None:
    async def completion_events(body_iterator) -> AsyncIterator[bytes]:
        stream = CompletionStream()
        async for chunk in sse_chunks(body_iterator):
            out = stream.feed(chunk)
            if out is not None:
                yield sse(out)
        yield DONE

    def joined_headers(responses: list[Response]) -> dict[str, str]:
        """Headers for a reply made of several: ``partial`` if they were not
        all served the same way, the age of the oldest, token counts summed."""
        headers = passthrough_headers(responses[0])
        if len(responses) == 1:
            return headers
        if len({r.headers["X-Softmaxx"] for r in responses}) > 1:
            headers["x-softmaxx"] = "partial"
        for name, combine in (("age", max), (BILLED_HEADER, sum), (SAVED_HEADER, sum)):
            values = [int(r.headers[name]) for r in responses if name in r.headers]
            if values:
                headers[name.lower()] = str(combine(values))
        return headers

    @app.post("/v1/completions", response_model=None)
    async def create_completion(request: Request) -> Response:
        """OpenAI's older Completions API: raw prompts, sent to the model
        server's own ``/completions``, served through the same exact cache,
        scheduler, router and billing as chat. The prompts of a list are
        served one by one, so those seen before are cache hits."""
        gw.metrics.by_api["completions"] += 1
        body = await json_object(request)
        prompts = split_prompts(body)
        request.state.raw_prompt = True
        if body.get("stream"):
            if len(prompts) > 1:
                raise BadRequest("a streamed request takes one prompt; send one request per prompt")
            response = await ask_chat(chat, request, to_chat(body, prompts[0]), always_usage=False)
            if not isinstance(response, StreamingResponse):
                return response
            return UpstreamStreamingResponse(
                completion_events(response.body_iterator),
                refused=gw.upstream_failed,
                broken=lambda exc: sse({"error": gw.upstream_broke(exc)}),
                inner=response, media_type="text/event-stream", headers=passthrough_headers(response),
            )
        if gw.tenants is not None and len(prompts) > 1:  # one request, however many prompts
            request.state.tenant = gw.tenants.identify(request.headers)
            gw.tenants.admit(request.state.tenant)
            request.state.admitted = True
        # A long list must not fill the scheduler's queue and shed itself.
        lanes = PROMPTS_AT_ONCE
        if gw.scheduler is not None:
            lanes = max(1, min(lanes, gw.scheduler.max_concurrency))
        lane = asyncio.Semaphore(lanes)

        async def answer(chat_body: dict) -> Response:
            async with lane:
                return await ask_chat(chat, request, chat_body)

        responses = await asyncio.gather(*[answer(b) for b in [to_chat(body, p) for p in prompts]])
        failed = next((r for r in responses if r.status_code >= 400), None)
        if failed is not None:
            return failed
        replies = [reply_from_chat(json.loads(r.body)) for r in responses]
        out = replies[0] if len(replies) == 1 else join_replies(replies, answer_count(body))
        return JSONResponse(out, headers=joined_headers(responses))
