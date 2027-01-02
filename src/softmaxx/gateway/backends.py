"""Backends the gateway forwards chat completion requests to."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

from ..costmodel import CostModel
from .completions import (
    chunk_to_chat,
    is_completion,
    raw_prompt,
    reply_to_chat,
    upstream_body,
)
from .media import is_text, media_tokens, stand_in
from .reasoning import reasoning_of

ChatRequest = dict[str, Any]
ChatResponse = dict[str, Any]


class Backend(Protocol):
    async def complete(self, body: ChatRequest) -> ChatResponse: ...

    def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Yield ``chat.completion.chunk`` dicts for a ``stream: true`` request."""
        ...


async def list_models(backend: Backend) -> list[str]:
    """Model ids a backend serves (``backend.models()``), deduplicated in
    order; ``[]`` for a backend that cannot list its models."""
    fn = getattr(backend, "models", None)
    if fn is None:
        return []
    return list(dict.fromkeys(await fn()))


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English)."""
    return max(1, len(text) // 4)


def prompt_text(body: ChatRequest) -> str:
    """The prompt as one string, for comparing prompts by their prefix. An
    image, sound, video or file is represented by a ``stand_in``."""
    return _prompt_text(body, stand_in)


def _prompt_text(body: ChatRequest, show_media: Callable[[Any], str]) -> str:
    if is_completion(body):  # a raw prompt, as text or token ids
        prompt = raw_prompt(body)
        return prompt if isinstance(prompt, str) else " ".join(map(str, prompt))
    parts = []
    for m in body.get("messages", []):
        content = m.get("content", "")
        if isinstance(content, list):  # OpenAI content parts
            content = " ".join(p.get("text", "") if is_text(p) else show_media(p) for p in content)
        if m.get("audio"):  # an earlier spoken answer, referred to by its id
            content = f"{content or ''}{show_media(m['audio'])}"
        parts.append(f"{m.get('role', '')}: {content}")
    return "\n".join(parts)


def prompt_tokens(body: ChatRequest) -> int:
    """Approximate input tokens of a chat request: the conversation with its
    images, sounds, videos and files, plus any tool definitions (sent to the
    model as part of the prompt) and, with tools, the reasoning of earlier turns (ignored by
    servers otherwise)."""
    if is_completion(body) and isinstance(raw_prompt(body), list):
        return len(raw_prompt(body))
    n = approx_tokens(_prompt_text(body, lambda part: ""))
    if not is_completion(body):
        n += media_tokens(body.get("messages", []))
    tools = body.get("tools")
    if tools:
        n += sum(len(reasoning_of(m)) for m in body.get("messages", [])) // 4
        n += approx_tokens(json.dumps(tools, separators=(",", ":"), sort_keys=True))
    return n


# What decides how a chat server writes the prompt, besides the messages.
PROMPT_OPTIONS = (
    "tools", "reasoning_effort", "chat_template", "chat_template_kwargs",
    "add_generation_prompt", "continue_final_message",
)


async def count_prompt(backend: Any, body: ChatRequest) -> tuple[int, bool]:
    """Input tokens of a chat request, and whether the model server counted
    them itself (``backend.count_tokens``) or they are an estimate. Media is
    always estimated: a tokenizer sees a placeholder, not an image's size."""
    fn = getattr(backend, "count_tokens", None)
    if fn is not None and (is_completion(body) or not media_tokens(body.get("messages", []))):
        n = await fn(body)
        if n is not None:
            return n, True
    return prompt_tokens(body), False


def max_output_tokens(body: ChatRequest, default: int = 32) -> int:
    """Output bound of a chat request under either of its two names."""
    return int(body.get("max_completion_tokens") or body.get("max_tokens") or default)


MAX_ANSWERS = 128  # OpenAI's limit on ``n``


def answer_count(body: ChatRequest) -> int:
    """How many answers (``n``) a chat request asks for. A value that is not a
    count is for the model server to refuse, and reads as one here."""
    n = body.get("n")
    return min(n, MAX_ANSWERS) if type(n) is int and n > 1 else 1


BLOCK_CHARS = 64  # about 16 tokens, the usual paged-KV block size


def prefix_blocks(text: str, block_chars: int = BLOCK_CHARS) -> list[str]:
    """Chained hashes of the full ``block_chars`` blocks of ``text``, so block
    ``i``'s hash identifies the whole prefix up to it (vLLM APC style)."""
    hashes, h = [], ""
    for i in range(0, len(text) - block_chars + 1, block_chars):
        h = hashlib.blake2b((h + text[i : i + block_chars]).encode(), digest_size=8).hexdigest()
        hashes.append(h)
    return hashes


class MockBackend:
    """Deterministic fake LLM whose latency follows the simulator's cost model.

    Useful for tests, demos and load tests without a GPU. ``time_scale``
    shrinks the simulated latency (0 means no sleeping at all).

    ``prefix_cache_blocks`` > 0 gives the replica its own LRU KV prefix cache
    of that many 64-character blocks, like a vLLM/SGLang server: the cached
    prefix of a prompt skips prefill. This is what makes routing matter when
    several replicas sit behind one gateway.

    ``quality(prompt)`` is the chance (0..1) that this model answers the
    prompt well. When a request asks for ``logprobs``, the reply carries
    OpenAI-style token logprobs: confident (about -0.05) for a good answer,
    unsure (about -2.5) otherwise, decided by a hash of the prompt so it is
    deterministic. This lets tests and benchmarks model a weaker, cheaper
    model for cascade routing.
    """

    def __init__(
        self,
        cost: CostModel | None = None,
        time_scale: float = 1.0,
        prefix_cache_blocks: int = 0,
        quality: Callable[[str], float] | None = None,
        model_id: str = "mock",
        embedding_dim: int = 64,
    ):
        self.cost = cost or CostModel()
        self.model_id = model_id
        self.quality = quality
        self.time_scale = time_scale
        self.prefix_cache_blocks = prefix_cache_blocks
        self._blocks: OrderedDict[str, None] = OrderedDict()
        self.calls = 0
        self.prompt_tokens_processed = 0
        self.prefix_tokens_reused = 0
        self.embedding_dim = embedding_dim
        self.embed_calls = 0
        self.embed_inputs = 0
        self.rerank_calls = 0
        self.rerank_documents = 0
        self.score_calls = 0
        self.score_pairs = 0

    def _prefix_hit_chars(self, prompt: str) -> int:
        """Look up and then insert ``prompt``'s blocks; return cached chars."""
        if self.prefix_cache_blocks <= 0:
            return 0
        blocks = prefix_blocks(prompt)
        hit = 0
        for h in blocks:
            if h not in self._blocks:
                break
            hit += 1
        for h in blocks:
            self._blocks[h] = None
            self._blocks.move_to_end(h)
        while len(self._blocks) > self.prefix_cache_blocks:
            self._blocks.popitem(last=False)
        return hit * BLOCK_CHARS

    def _account(self, body: ChatRequest) -> tuple[str, int, int, int]:
        """Return the prompt, its token count, the output length, and how many
        prompt tokens still need prefill after the replica's prefix cache."""
        self.calls += 1
        prompt = prompt_text(body)
        n_prompt = prompt_tokens(body)
        cached = max(0, min(n_prompt - 1, self._prefix_hit_chars(prompt) // 4))
        self.prefix_tokens_reused += cached
        self.prompt_tokens_processed += n_prompt - cached
        return prompt, n_prompt, max_output_tokens(body), n_prompt - cached

    async def _sleep(self, seconds: float) -> None:
        if self.time_scale > 0:
            await asyncio.sleep(seconds * self.time_scale)

    async def models(self) -> list[str]:
        return [self.model_id]

    async def complete(self, body: ChatRequest) -> ChatResponse:
        prompt, n_prompt, n_out, n_prefill = self._account(body)
        step = self.cost.decode_step_time(answer_count(body), n_prompt)
        await self._sleep(self.cost.prefill_time(n_prefill) + n_out * step)
        resp = self._response(body, prompt, n_prompt, n_out)
        return self._report_cached(resp, n_prompt - n_prefill)

    def _report_cached(self, resp: ChatResponse, cached: int) -> ChatResponse:
        """Say how much of the prompt was cached, as vLLM does: not at all when
        nothing was."""
        if cached:
            resp["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
        return resp

    async def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Stream the same reply as ``complete``: the first chunk arrives after
        prefill, the rest are paced by the decode step time."""
        from .streaming import response_to_chunks

        prompt, n_prompt, n_out, n_prefill = self._account(body)
        await self._sleep(self.cost.prefill_time(n_prefill))
        resp = self._response(body, prompt, n_prompt, n_out)
        chunks = list(response_to_chunks(self._report_cached(resp, n_prompt - n_prefill)))
        decode = n_out * self.cost.decode_step_time(answer_count(body), n_prompt)
        step = decode / max(1, len(chunks) - 1)
        for i, chunk in enumerate(chunks):
            if i:
                await self._sleep(step)
            yield chunk

    async def embed(self, body: dict[str, Any]) -> dict[str, Any]:
        """OpenAI ``embeddings.create``: a deterministic unit vector per input
        (``dimensions`` long, default ``embedding_dim``), after one batched
        prefill over all inputs."""
        import random

        raw = body.get("input")
        items = [raw] if isinstance(raw, str) or (raw and isinstance(raw[0], int)) else raw
        dims = int(body.get("dimensions") or self.embedding_dim)
        self.embed_calls += 1
        self.embed_inputs += len(items)
        counts = [len(x) if isinstance(x, list) else approx_tokens(x) for x in items]
        await self._sleep(self.cost.prefill_time(sum(counts)))
        data = []
        for i, item in enumerate(items):
            seed = hashlib.sha256(repr(item).encode()).digest()
            rng = random.Random(seed)
            vec = [rng.gauss(0.0, 1.0) for _ in range(dims)]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            data.append({"object": "embedding", "index": i, "embedding": [v / norm for v in vec]})
        total = sum(counts)
        return {
            "object": "list",
            "data": data,
            "model": body.get("model", self.model_id),
            "usage": {"prompt_tokens": total, "total_tokens": total},
        }

    async def rerank(self, body: dict[str, Any]) -> dict[str, Any]:
        """vLLM's ``/v1/rerank``, with the scores of :meth:`_score_pairs`."""
        docs = body["documents"]
        self.rerank_calls += 1
        self.rerank_documents += len(docs)
        scores, total = await self._score_pairs([body["query"]] * len(docs), docs)
        results = [{"index": i, "relevance_score": score} for i, score in enumerate(scores)]
        results.sort(key=lambda r: -r["relevance_score"])
        return {
            "id": "rerank-mock",
            "model": body.get("model", self.model_id),
            "results": results[: body.get("top_n") or len(results)],
            "usage": {"prompt_tokens": total, "total_tokens": total},
        }

    async def score(self, body: dict[str, Any]) -> dict[str, Any]:
        """vLLM's ``/v1/score``: the same scores as :meth:`rerank`, unsorted."""
        from .rerank import check_score

        _, queries, docs = check_score(body)
        self.score_calls += 1
        self.score_pairs += len(docs)
        if len(queries) != len(docs):
            queries = queries * len(docs)
        scores, total = await self._score_pairs(queries, docs)
        return {
            "id": "score-mock",
            "object": "list",
            "created": int(time.time()),
            "model": body.get("model", self.model_id),
            "data": [{"index": i, "object": "score", "score": s} for i, s in enumerate(scores)],
            "usage": {"prompt_tokens": total, "total_tokens": total},
        }

    async def _score_pairs(self, queries: list[Any], docs: list[Any]) -> tuple[list[float], int]:
        """Scores a document by the share of the query's words it has, plus a
        little that depends on the pair, after one batched prefill over all
        pairs. Also returns the tokens read."""
        from .rerank import text_tokens

        def text(content: Any) -> str:
            return content if isinstance(content, str) else json.dumps(content, sort_keys=True)

        pairs = list(zip(queries, docs, strict=True))
        total = sum(text_tokens(query) + text_tokens(doc) for query, doc in pairs)
        await self._sleep(self.cost.prefill_time(total))
        scores = []
        for query, doc in pairs:
            words = set(text(query).lower().split())
            shared = len(words & set(text(doc).lower().split())) / max(1, len(words))
            noise = hashlib.sha256(f"{text(query)}\n{text(doc)}".encode()).digest()[0] / 255
            scores.append(0.9 * shared + 0.1 * noise)
        return scores, total

    def _response(self, body: ChatRequest, prompt: str, n_prompt: int, n_out: int) -> ChatResponse:
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:12]
        n = answer_count(body)
        choices = [self._choice(body, prompt, i, n_out) for i in range(n)]
        return {
            "id": f"chatcmpl-mock-{digest}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "mock"),
            "choices": choices,
            "usage": {
                "prompt_tokens": n_prompt,
                "completion_tokens": n * n_out,
                "total_tokens": n_prompt + n * n_out,
            },
        }

    def _choice(self, body: ChatRequest, prompt: str, index: int, n_out: int) -> dict[str, Any]:
        """Answer number ``index``; each differs, and is good or bad on its own."""
        seed = f"{prompt}\x00{index}" if index else prompt
        digest = hashlib.sha256(seed.encode()).hexdigest()[:12]
        text = f"mock reply {digest}"
        if is_completion(body) and body.get("echo") and isinstance(raw_prompt(body), str):
            text = raw_prompt(body) + text
        choice: dict[str, Any] = {
            "index": index,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }
        if body.get("logprobs"):
            good = int(digest, 16) / 16**12 < (self.quality(prompt) if self.quality else 1.0)
            lp = -0.05 if good else -2.5
            choice["logprobs"] = {
                "content": [{"token": f"t{i}", "logprob": lp} for i in range(min(n_out, 16))]
            }
        return choice


def _names_the_model(resp: Any) -> bool:
    """Whether a 404 is about the model asked for, not about the endpoint."""
    try:
        return resp.json()["error"]["param"] == "model"
    except (ValueError, KeyError, TypeError):
        return False


def read_reply(resp: Any) -> dict[str, Any]:
    """The JSON object in a reply that says it went well."""
    from .errors import UnreadableReply

    try:
        reply = resp.json()
    except ValueError:
        reply = None
    if not isinstance(reply, dict):
        raise UnreadableReply("not valid JSON")
    return reply


class OpenAICompatibleBackend:
    """Forwards to any OpenAI-compatible server (vLLM, SGLang, OpenAI, ...).

    ``timeout`` is the longest silence to accept, in seconds: the whole wait
    for a plain reply, the gap between chunks for a streamed one. Connecting
    gets at most ``CONNECT_TIMEOUT``, so a dead host fails over quickly.

    The client opens as many connections as there are calls. httpx would stop
    at 100 and queue the rest where neither the scheduler nor the metrics see
    them; ``--max-concurrency`` is the place to set a limit.
    """

    CONNECT_TIMEOUT = 10.0
    COUNT_TIMEOUT = 2.0  # an estimate now beats an exact count later
    COUNT_RETRY = 600.0  # how long to leave a server alone that has no tokenizer endpoint
    IDLE_CONNECTIONS = 100  # kept open for reuse between bursts

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 600.0):
        import httpx

        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=min(timeout, self.CONNECT_TIMEOUT)),
            limits=httpx.Limits(
                max_connections=None, max_keepalive_connections=self.IDLE_CONNECTIONS
            ),
        )
        # Says which server this is, in files too, so without any password in it.
        self.base_url = str(self.client.base_url.copy_with(userinfo=b""))
        self._no_count_until = 0.0
        self._llama_cpp = False  # it counts tokens in a way of its own

    async def count_tokens(self, body: ChatRequest) -> int | None:
        """The prompt's exact length as this server counts it, with the model's
        chat template. None if the server cannot say, for any reason.

        vLLM and SGLang answer on ``/tokenize``. llama.cpp has an endpoint of that
        name too, for bare text only: it answers a chat with an empty list, and
        counts chats elsewhere."""
        import httpx

        if is_completion(body) and isinstance(raw_prompt(body), list):
            return len(raw_prompt(body))
        if time.monotonic() < self._no_count_until:
            return None
        raw = is_completion(body)
        keep = ("model",) if raw else ("model", "messages", *PROMPT_OPTIONS)
        ask = {k: body[k] for k in keep if body.get(k) is not None}
        if raw:
            ask["prompt"] = raw_prompt(body)
        try:
            if not self._llama_cpp:
                resp = await self._post_beside_v1("/tokenize", ask)
                if resp.is_success:
                    reply = resp.json()
                    if type(reply.get("count")) is int:
                        return reply["count"]
                    self._llama_cpp = isinstance(reply.get("tokens"), list)
            if self._llama_cpp:
                if raw:
                    text = {"content": raw_prompt(body), "add_special": True, "parse_special": True}
                    resp = await self._post_beside_v1("/tokenize", text)
                    count = len(resp.json()["tokens"]) if resp.is_success else None
                else:
                    resp = await self._post_beside_v1("/v1/chat/completions/input_tokens", ask)
                    count = resp.json().get("input_tokens") if resp.is_success else None
                if type(count) is int:
                    return count
                self._llama_cpp = False  # another server may have taken over the address
        except (httpx.HTTPError, ValueError, AttributeError, KeyError, TypeError):
            return None
        if resp.status_code in (401, 403, 404, 405, 501) and not _names_the_model(resp):
            self._no_count_until = time.monotonic() + self.COUNT_RETRY
        return None

    async def _post_beside_v1(self, path: str, body: dict) -> Any:
        base = self.client.base_url
        url = base.copy_with(path=base.path.rstrip("/").removesuffix("/v1") + path)
        return await self.client.post(url, json=body, timeout=self.COUNT_TIMEOUT)

    async def complete(self, body: ChatRequest) -> ChatResponse:
        if is_completion(body):
            resp = await self.client.post("/completions", json=upstream_body(body))
            resp.raise_for_status()
            return reply_to_chat(read_reply(resp))
        resp = await self.client.post("/chat/completions", json=body)
        resp.raise_for_status()
        return read_reply(resp)

    async def stream(self, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Relay the upstream SSE stream chunk by chunk. Always asks for the
        final usage chunk, which billing needs; the gateway passes it on only
        to clients that asked. An error event in the stream is raised, not
        relayed as a chunk."""
        from .errors import UnreadableReply, UpstreamStreamError
        from .streaming import parse_sse_line

        body = {**body, "stream": True}
        options = body.get("stream_options") or {}
        if isinstance(options, dict):  # anything else is for the upstream to refuse
            body["stream_options"] = {**options, "include_usage": True}
        raw = is_completion(body)
        path = "/completions" if raw else "/chat/completions"
        async with self.client.stream("POST", path, json=upstream_body(body) if raw else body) as resp:
            if resp.is_error:
                await resp.aread()  # the error keeps the body, which says what is wrong
            resp.raise_for_status()
            empty, ended = True, False
            async for line in resp.aiter_lines():
                try:
                    chunk = parse_sse_line(line)
                except ValueError:
                    raise UnreadableReply("not valid JSON") from None
                if chunk is None:
                    ended = ended or line.removeprefix("data:").strip() == "[DONE]"
                    continue
                if chunk.get("error"):
                    raise UpstreamStreamError(chunk["error"])
                empty = False
                ended = ended or any(c.get("finish_reason") for c in chunk.get("choices") or ())
                yield chunk_to_chat(chunk) if raw else chunk
            if empty or not ended:  # closed politely, by a proxy in between for example
                raise UnreadableReply("empty" if empty else "cut off")

    async def embed(self, body: dict[str, Any]) -> dict[str, Any]:
        resp = await self.client.post("/embeddings", json=body)
        resp.raise_for_status()
        return read_reply(resp)

    async def rerank(self, body: dict[str, Any]) -> dict[str, Any]:
        resp = await self.client.post("/rerank", json=body)
        resp.raise_for_status()
        return read_reply(resp)

    async def score(self, body: dict[str, Any]) -> dict[str, Any]:
        resp = await self.client.post("/score", json=body)
        resp.raise_for_status()
        return read_reply(resp)

    async def models(self) -> list[str]:
        """Ids from the upstream's ``GET /models``."""
        resp = await self.client.get("/models")
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]

    async def aclose(self) -> None:
        await self.client.aclose()
