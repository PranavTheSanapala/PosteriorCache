"""Load generator for live OpenAI-compatible endpoints.

Sends streaming ``/v1/chat/completions`` requests to any OpenAI-compatible
server (vLLM, SGLang, TGI, llama.cpp, the PosteriorCache gateway, ...) and
measures time to first token (TTFT), time per output token (TPOT) and
end-to-end latency per request.

The summary uses the same field names as ``vllm bench serve --save-result``
(``completed``, ``total_input_tokens``, ``mean_ttft_ms``, ``mean_tpot_ms``,
``max_concurrency``...), so a sweep run with this tool can be fed straight
into ``posteriorcache-calibrate`` to fit the simulator's cost model.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .entrypoints import add_version_flag

Messages = list[dict[str, Any]]

# Delta fields that hold generated text; reasoning goes by either name.
_GENERATED = ("content", "reasoning_content", "reasoning")

_WORDS = (
    "cache token prefix decode prefill batch latency throughput memory block "
    "request model serve kernel queue policy posterior reuse session tenant"
).split()


@dataclass
class RequestResult:
    ok: bool
    prompt_tokens: int = 0
    output_tokens: int = 0
    ttft_s: float = 0.0
    e2e_s: float = 0.0
    error: str = ""
    served: str = ""  # the gateway's X-PosteriorCache header, empty from other servers

    @property
    def tpot_s(self) -> float:
        """Mean inter-token time after the first token (0 for 1-token replies)."""
        if self.output_tokens <= 1:
            return 0.0
        return (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)


@dataclass
class LoadConfig:
    base_url: str
    model: str = "default"
    max_tokens: int = 64
    concurrency: int = 8
    rate: float | None = None  # Poisson arrivals per second; None = closed loop
    api_key: str | None = None
    timeout_s: float = 300.0
    seed: int = 0
    extra_body: dict[str, Any] = field(default_factory=dict)


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def shared_prefix_prompts(
    n: int,
    prefix_tokens: int = 512,
    unique_tokens: int = 64,
    n_prefixes: int = 4,
    seed: int = 0,
) -> list[Messages]:
    """Prompts that share one of ``n_prefixes`` long system prompts.

    This is the traffic shape prefix caching targets (RAG templates, agent
    system prompts); ``n_prefixes=n`` gives no sharing at all. Lengths are
    approximate (one word is roughly one token).
    """
    rng = random.Random(seed)

    def words(k: int) -> str:
        return " ".join(rng.choice(_WORDS) for _ in range(k))

    prefixes = [f"[system prompt {i}] " + words(prefix_tokens) for i in range(n_prefixes)]
    out = []
    for i in range(n):
        out.append(
            [
                {"role": "system", "content": prefixes[rng.randrange(n_prefixes)]},
                {"role": "user", "content": f"question {i}: " + words(unique_tokens)},
            ]
        )
    return out


def server_root(url: str) -> str:
    """The server's address without ``/v1``, which the request paths add."""
    return url.rstrip("/").removesuffix("/v1")


def _error_message(body: Any) -> str:
    """What went wrong, from an OpenAI-style error body or stream event."""
    error = body.get("error", body) if isinstance(body, dict) else body
    if isinstance(error, dict):
        error = error.get("message") or error.get("type") or error
    return str(error)


def _http_error(resp) -> str:
    try:
        return f"HTTP {resp.status_code}: {_error_message(resp.json())}"
    except ValueError:  # not JSON
        return f"HTTP {resp.status_code}"


def _messages_text(messages: Messages) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages)


async def send_one(client, cfg: LoadConfig, messages: Messages) -> RequestResult:
    """Send one streaming chat completion and time it.

    The first token is the first one generated, so a reasoning model's hidden
    thinking counts. A stream that reports an error or stops short is a failure,
    whatever its HTTP status was.
    """
    body = {
        "model": cfg.model,
        "messages": messages,
        "max_tokens": cfg.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **cfg.extra_body,
    }
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    start = time.perf_counter()
    first = None
    chunks = 0
    finished = False
    usage: dict[str, Any] = {}
    try:
        async with client.stream(
            "POST", "/v1/chat/completions", json=body, headers=headers
        ) as resp:
            if resp.status_code != 200:
                await resp.aread()
                return RequestResult(ok=False, error=_http_error(resp))
            served = resp.headers.get("X-PosteriorCache", "")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    finished = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    return RequestResult(ok=False, error=_error_message(event))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    finished = finished or bool(choice.get("finish_reason"))
                    if any(delta.get(name) for name in _GENERATED):
                        if first is None:
                            first = time.perf_counter()
                        chunks += 1
    except Exception as exc:  # network errors, bad JSON, timeouts
        return RequestResult(ok=False, error=f"{type(exc).__name__}: {exc}")
    end = time.perf_counter()
    if not finished:
        return RequestResult(ok=False, error="the stream ended before the answer did")
    if first is None:
        first = end
    return RequestResult(
        ok=True,
        prompt_tokens=int(usage.get("prompt_tokens") or approx_tokens(_messages_text(messages))),
        output_tokens=int(usage.get("completion_tokens") or chunks),
        ttft_s=first - start,
        e2e_s=end - start,
        served=served,
    )


async def run_load(
    cfg: LoadConfig, prompts: Sequence[Messages], client=None
) -> tuple[list[RequestResult], float]:
    """Send all prompts with at most ``cfg.concurrency`` in flight.

    With ``cfg.rate`` set, requests arrive as a Poisson process (open loop);
    otherwise each worker sends the next request as soon as one finishes.
    Returns the per-request results and the wall-clock duration.
    """
    import httpx

    own = client is None
    if own:
        # httpx would cap a run at 100 connections, whatever the concurrency.
        client = httpx.AsyncClient(
            base_url=server_root(cfg.base_url),
            timeout=cfg.timeout_s,
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
        )
    sem = asyncio.Semaphore(cfg.concurrency)
    rng = random.Random(cfg.seed)
    results: list[RequestResult] = []

    async def one(delay: float, messages: Messages) -> None:
        if delay:
            await asyncio.sleep(delay)
        async with sem:
            results.append(await send_one(client, cfg, messages))

    delays, t = [], 0.0
    for _ in prompts:
        if cfg.rate:
            t += rng.expovariate(cfg.rate)
        delays.append(t)
    start = time.perf_counter()
    try:
        await asyncio.gather(*(one(d, p) for d, p in zip(delays, prompts, strict=True)))
    finally:
        if own:
            await client.aclose()
    return results, time.perf_counter() - start


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarize(results: Sequence[RequestResult], cfg: LoadConfig, duration_s: float) -> dict:
    """Summary in ``vllm bench serve --save-result`` field names."""
    ok = [r for r in results if r.ok]
    ttft = [r.ttft_s * 1000 for r in ok]
    tpot = [r.tpot_s * 1000 for r in ok if r.output_tokens > 1]
    e2e = [r.e2e_s * 1000 for r in ok]
    out_tokens = sum(r.output_tokens for r in ok)
    mean = statistics.fmean
    return {
        "backend": "openai-chat",
        "base_url": cfg.base_url,
        "model_id": cfg.model,
        "num_prompts": len(results),
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "max_concurrency": cfg.concurrency,
        "request_rate": cfg.rate or "inf",
        "duration": duration_s,
        "total_input_tokens": sum(r.prompt_tokens for r in ok),
        "total_output_tokens": out_tokens,
        "request_throughput": len(ok) / duration_s if duration_s else 0.0,
        "output_throughput": out_tokens / duration_s if duration_s else 0.0,
        "mean_ttft_ms": mean(ttft) if ttft else 0.0,
        "median_ttft_ms": _pct(ttft, 0.5),
        "p99_ttft_ms": _pct(ttft, 0.99),
        "mean_tpot_ms": mean(tpot) if tpot else 0.0,
        "median_tpot_ms": _pct(tpot, 0.5),
        "p99_tpot_ms": _pct(tpot, 0.99),
        "mean_e2el_ms": mean(e2e) if e2e else 0.0,
        "median_e2el_ms": _pct(e2e, 0.5),
        "p99_e2el_ms": _pct(e2e, 0.99),
    }


def main(argv: list[str] | None = None) -> None:
    """``posteriorcache-loadgen``: benchmark a live OpenAI-compatible endpoint."""
    import argparse
    import os

    p = argparse.ArgumentParser(
        prog="posteriorcache-loadgen",
        description="Benchmark a live OpenAI-compatible /v1/chat/completions endpoint.",
    )
    add_version_flag(p)
    p.add_argument("--base-url", required=True, help="e.g. http://localhost:8000")
    p.add_argument("--model", default="default")
    p.add_argument("--num-prompts", type=int, default=100)
    p.add_argument(
        "--concurrency", type=int, nargs="+", default=[8],
        help="one or more max in-flight values; several values run a sweep",
    )
    p.add_argument("--rate", type=float, default=None, help="Poisson req/s (default: closed loop)")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--prefix-tokens", type=int, default=512)
    p.add_argument("--unique-tokens", type=int, default=64)
    p.add_argument("--n-prefixes", type=int, default=4)
    p.add_argument(
        "--temperature", type=float, default=None,
        help="0 makes answers repeatable, which the gateway needs to cache them",
    )
    p.add_argument(
        "--ignore-eos", action="store_true",
        help="always generate --max-tokens tokens (vLLM and SGLang)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="append one vllm-style JSON summary per run (JSON lines)")
    args = p.parse_args(argv)

    prompts = shared_prefix_prompts(
        args.num_prompts, args.prefix_tokens, args.unique_tokens, args.n_prefixes, args.seed
    )
    extra_body: dict[str, Any] = {}
    if args.temperature is not None:
        extra_body["temperature"] = args.temperature
    if args.ignore_eos:
        extra_body["ignore_eos"] = True
    for conc in args.concurrency:
        cfg = LoadConfig(
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            concurrency=conc,
            rate=args.rate,
            api_key=os.environ.get("OPENAI_API_KEY"),
            seed=args.seed,
            extra_body=extra_body,
        )
        results, duration = asyncio.run(run_load(cfg, prompts))
        s = summarize(results, cfg, duration)
        print(
            f"conc={conc:<4} done={s['completed']}/{s['num_prompts']} "
            f"req/s={s['request_throughput']:.2f} tok/s={s['output_throughput']:.1f} "
            f"TTFT mean/p99={s['mean_ttft_ms']:.0f}/{s['p99_ttft_ms']:.0f} ms "
            f"TPOT mean={s['mean_tpot_ms']:.1f} ms"
        )
        if s["failed"]:
            print("  first failure: " + next(r.error for r in results if not r.ok))
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
