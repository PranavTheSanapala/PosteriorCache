"""Backends the gateway forwards chat completion requests to."""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, AsyncIterator, Protocol

from ..costmodel import CostModel

ChatRequest = dict[str, Any]
ChatResponse = dict[str, Any]


class Backend(Protocol):
    async def complete(self, body: ChatRequest) -> ChatResponse: ...

    def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Yield ``chat.completion.chunk`` dicts for a ``stream: true`` request."""
        ...


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English)."""
    return max(1, len(text) // 4)


def prompt_text(body: ChatRequest) -> str:
    parts = []
    for m in body.get("messages", []):
        content = m.get("content", "")
        if isinstance(content, list):  # OpenAI content parts
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(f"{m.get('role', '')}: {content}")
    return "\n".join(parts)


class MockBackend:
    """Deterministic fake LLM whose latency follows the simulator's cost model.

    Useful for tests, demos and load tests without a GPU. ``time_scale``
    shrinks the simulated latency (0 means no sleeping at all).
    """

    def __init__(self, cost: CostModel | None = None, time_scale: float = 1.0):
        self.cost = cost or CostModel()
        self.time_scale = time_scale
        self.calls = 0
        self.prompt_tokens_processed = 0

    def _account(self, body: ChatRequest) -> tuple[str, int, int]:
        self.calls += 1
        prompt = prompt_text(body)
        n_prompt = approx_tokens(prompt)
        self.prompt_tokens_processed += n_prompt
        return prompt, n_prompt, int(body.get("max_tokens") or 32)

    async def _sleep(self, seconds: float) -> None:
        if self.time_scale > 0:
            await asyncio.sleep(seconds * self.time_scale)

    async def complete(self, body: ChatRequest) -> ChatResponse:
        prompt, n_prompt, n_out = self._account(body)
        await self._sleep(
            self.cost.prefill_time(n_prompt) + n_out * self.cost.decode_step_time(1, n_prompt)
        )
        return self._response(body, prompt, n_prompt, n_out)

    async def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Stream the same reply as ``complete``: the first chunk arrives after
        prefill, the rest are paced by the decode step time."""
        from .streaming import response_to_chunks

        prompt, n_prompt, n_out = self._account(body)
        await self._sleep(self.cost.prefill_time(n_prompt))
        chunks = list(response_to_chunks(self._response(body, prompt, n_prompt, n_out)))
        step = n_out * self.cost.decode_step_time(1, n_prompt) / max(1, len(chunks) - 1)
        for i, chunk in enumerate(chunks):
            if i:
                await self._sleep(step)
            yield chunk

    def _response(self, body: ChatRequest, prompt: str, n_prompt: int, n_out: int) -> ChatResponse:
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:12]
        text = f"mock reply {digest}"
        return {
            "id": f"chatcmpl-mock-{digest}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "mock"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": n_prompt,
                "completion_tokens": n_out,
                "total_tokens": n_prompt + n_out,
            },
        }


class OpenAICompatibleBackend:
    """Forwards to any OpenAI-compatible server (vLLM, SGLang, OpenAI, ...)."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 120.0):
        import httpx

        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout
        )

    async def complete(self, body: ChatRequest) -> ChatResponse:
        resp = await self.client.post("/chat/completions", json=body)
        resp.raise_for_status()
        return resp.json()

    async def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Relay the upstream SSE stream chunk by chunk. Asks for a final usage
        chunk (``stream_options.include_usage``) unless the client set it."""
        from .streaming import parse_sse_line

        body = {**body, "stream": True}
        body.setdefault("stream_options", {"include_usage": True})
        async with self.client.stream("POST", "/chat/completions", json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                chunk = parse_sse_line(line)
                if chunk is not None:
                    yield chunk

    async def aclose(self) -> None:
        await self.client.aclose()
