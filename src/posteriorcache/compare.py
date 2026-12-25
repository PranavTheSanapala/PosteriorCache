"""Measure a real model server with and without the gateway in front of it.

``posteriorcache-compare --base-url http://localhost:8000`` starts a gateway in
front of a running OpenAI-compatible server (vLLM, SGLang, ...), sends the same
traffic to the server directly and through the gateway, and writes a report.

What keeps the comparison fair:

* **No path warms the other.** The server's own prefix cache would make
  whichever path runs second look faster, so every run marks its prompts with a
  tag of its own. Within a run, prefixes are still shared as in real traffic.
* **Drift averages out.** Every round runs both paths, taking turns at going
  first, and changes are computed within a round, then reported with their range.
* **The gateway's cost shows.** Traffic without repeats is part of the default
  sweep: the gateway cannot win there, only add latency.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import re
import shlex
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from . import __version__
from .entrypoints import add_version_flag
from .loadgen import LoadConfig, Messages, run_load, server_root, shared_prefix_prompts, summarize

DIRECT, GATEWAY = "direct", "gateway"
# X-PosteriorCache values of requests that caused no call to the model server.
SERVED_BY_GATEWAY = frozenset({"hit", "semantic", "coalesced"})


@dataclass
class Plan:
    model: str
    requests: int = 200
    rounds: int = 3
    repeat_shares: Sequence[float] = (0.0, 0.3, 0.6)
    concurrency: int = 16
    max_tokens: int = 128
    prefix_tokens: int = 512
    unique_tokens: int = 64
    n_prefixes: int = 4
    warmup: int = 4
    seed: int = 0
    api_key: str | None = None
    extra_body: dict[str, Any] = field(default_factory=lambda: {"temperature": 0})


def traffic(plan: Plan, repeat_share: float, seed: int, tag: str) -> list[Messages]:
    """``plan.requests`` prompts, of which ``repeat_share`` are exact repeats of
    an earlier one. ``tag`` opens every prompt, so that runs with different tags
    have no prefix in common while their traffic is otherwise the same."""
    n = plan.requests
    fresh = shared_prefix_prompts(n, plan.prefix_tokens, plan.unique_tokens, plan.n_prefixes, seed)
    rng = random.Random(seed)
    repeats = set(rng.sample(range(1, n), min(n - 1, round(repeat_share * n))))
    asked: list[Messages] = []
    out = []
    for i, messages in enumerate(fresh):
        if i in repeats:
            messages = rng.choice(asked)
        else:
            asked.append(messages)
        system, *rest = messages
        out.append([{**system, "content": f"[run {tag}] {system['content']}"}, *rest])
    return out


async def measure(url: str, plan: Plan, prompts: Sequence[Messages]) -> dict[str, Any]:
    cfg = LoadConfig(
        base_url=url,
        model=plan.model,
        max_tokens=plan.max_tokens,
        concurrency=plan.concurrency,
        api_key=plan.api_key,
        extra_body=plan.extra_body,
    )
    results, duration = await run_load(cfg, prompts)
    summary = summarize(results, cfg, duration)
    del summary["base_url"]  # reports get shared, addresses should not be
    summary["served_by_gateway"] = sum(r.ok and r.served in SERVED_BY_GATEWAY for r in results)
    summary["joined_running_call"] = sum(r.ok and r.served == "coalesced" for r in results)
    summary["first_failure"] = next((r.error for r in results if not r.ok), "")
    return summary


async def compare(
    plan: Plan, urls: dict[str, str], on_run: Callable[[dict[str, Any]], None] = lambda run: None
) -> list[dict[str, Any]]:
    """Run the whole plan; ``on_run`` sees each run as soon as it is done."""
    # Tags differ between invocations too: the server may still hold our last one.
    session = f"{random.SystemRandom().getrandbits(32):08x}"
    tags = (f"{session}-{i:04d}" for i in range(10_000))
    for path, url in urls.items():
        warm = await measure(url, plan, traffic(plan, 0.0, plan.seed, next(tags))[: plan.warmup])
        if plan.warmup and not warm["completed"]:
            raise RuntimeError(f"no request succeeded on the {path} path: {warm['first_failure']}")
    runs = []
    for round_ in range(plan.rounds):
        for k, share in enumerate(plan.repeat_shares):
            order = list(urls) if (round_ + k) % 2 == 0 else list(urls)[::-1]
            for path in order:
                prompts = traffic(plan, share, plan.seed + round_, next(tags))
                run = {"round": round_, "repeat_share": share, "path": path}
                run |= await measure(urls[path], plan, prompts)
                runs.append(run)
                on_run(run)
    return runs


def _ratio(new: float, old: float) -> float | None:
    return new / old if new > 0 and old > 0 else None


def changes(runs: Sequence[dict[str, Any]], share: float, metric: str) -> list[float]:
    """gateway / direct for ``metric``, one value per round that has both."""
    by_round: dict[int, dict[str, float]] = {}
    for run in runs:
        if run["repeat_share"] == share and run["completed"]:
            by_round.setdefault(run["round"], {})[run["path"]] = run[metric]
    ratios = [_ratio(r[GATEWAY], r[DIRECT]) for r in by_round.values() if len(r) == 2]
    return [r for r in ratios if r is not None]


def _describe(ratios: Sequence[float]) -> str:
    if not ratios:
        return "n/a"
    text = f"{statistics.median(ratios):.2f}x"
    if len(ratios) == 1:
        return f"{text} (one round)"
    low, high = min(ratios), max(ratios)
    unclear = ", no clear change" if low <= 1 <= high else ""
    return f"{text} ({low:.2f} to {high:.2f}{unclear})"


def report(setup: dict[str, Any], runs: Sequence[dict[str, Any]]) -> str:
    """The results as Markdown. Each cell is the median over the rounds."""
    gpu_price = setup.get("gpu_price")
    lines = [f"# {setup['model']}: gateway vs. direct", ""]
    lines += [f"- {name}: {setup[key]}" for name, key in _SETUP_LINES if setup.get(key)]
    lines += [
        f"- Load: {setup['requests']} requests per run, {setup['concurrency']} at a time, "
        f"{setup['rounds']} round(s); prompts of about "
        f"{setup['prefix_tokens']} shared + {setup['unique_tokens']} own words, "
        f"up to {setup['max_tokens']} output tokens",
        "",
        "Repeats are exact copies of an earlier prompt in the same run. Cells are medians over "
        "the rounds. \"Joined\" requests are the part of the answered ones that asked for an answer "
        "still being generated: they cost the server nothing, but wait for that answer.",
        "",
    ]
    header = ["repeats", "path", "answered by the gateway", "joined", "req/s", "output tok/s",
              "TTFT p50 (ms)", "TTFT p99 (ms)", "E2E p50 (ms)"]
    if gpu_price:
        header.append("$ per 1M output tokens")
    lines += ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    shares = sorted({run["repeat_share"] for run in runs})
    for share in shares:
        for path in (DIRECT, GATEWAY):
            cell = [r for r in runs
                    if r["repeat_share"] == share and r["path"] == path and r["completed"]]
            if not cell:
                continue

            def mid(metric: str, cell: list = cell) -> float:
                return statistics.median(r[metric] for r in cell)

            served, joined = (
                f"{statistics.median(r[key] / r['completed'] for r in cell):.0%}" if path == GATEWAY else ""
                for key in ("served_by_gateway", "joined_running_call")
            )
            row = [f"{share:.0%}", path, served, joined,
                   f"{mid('request_throughput'):.2f}", f"{mid('output_throughput'):,.0f}",
                   f"{mid('median_ttft_ms'):,.0f}", f"{mid('p99_ttft_ms'):,.0f}",
                   f"{mid('median_e2el_ms'):,.0f}"]
            if gpu_price:
                rate = mid("output_throughput")
                row.append(f"{gpu_price / 3600 / rate * 1e6:.2f}" if rate else "n/a")
            lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "Gateway relative to direct, compared within each round: median (lowest to highest "
        "round). Above 1 is better for req/s, below 1 for latency.",
        "",
        "| repeats | req/s | TTFT p50 | TTFT p99 | E2E p50 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for share in shares:
        cells = [_describe(changes(runs, share, m)) for m in
                 ("request_throughput", "median_ttft_ms", "p99_ttft_ms", "median_e2el_ms")]
        lines.append(f"| {share:.0%} | " + " | ".join(cells) + " |")
    failed = {path: sum(r["failed"] for r in runs if r["path"] == path) for path in (DIRECT, GATEWAY)}
    if any(failed.values()):
        first = next(r["first_failure"] for r in runs if r["failed"])
        lines += ["", f"**Failed requests** (not in the numbers above): {failed[DIRECT]} direct, "
                  f"{failed[GATEWAY]} through the gateway. First failure: {first}"]
    return "\n".join(lines) + "\n"


_SETUP_LINES = (
    ("Hardware", "hardware"),
    ("Model server", "server"),
    ("Gateway", "gateway"),
    ("Date", "date"),
    ("GPU price ($/hour)", "gpu_price"),
)


def local_gpus() -> str:
    """The GPUs of this machine as ``nvidia-smi`` names them, or ""."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    names = [line.strip() for line in out.splitlines() if line.strip()]
    return "; ".join(f"{names.count(n)} x {n}" for n in dict.fromkeys(names))


def probe(url: str, api_key: str | None) -> tuple[list[str], str]:
    """The served model names, and the server's version if it tells (vLLM does)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(base_url=url, headers=headers, timeout=10) as client:
        reply = client.get("/v1/models")
        reply.raise_for_status()
        models = [m["id"] for m in reply.json()["data"]]
        version = ""
        with contextlib.suppress(httpx.HTTPError, ValueError, KeyError, TypeError):
            version = f"vLLM {client.get('/version').raise_for_status().json()['version']}"
    return models, version


@contextlib.contextmanager
def running_gateway(
    upstream: str, api_key: str | None = None, extra_args: Sequence[str] = (), ready_s: float = 30.0
) -> Iterator[str]:
    """A gateway process of its own in front of ``upstream``; yields its address."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ)
    if api_key:
        env["POSTERIORCACHE_API_KEY"] = api_key
    command = [sys.executable, "-m", "posteriorcache.gateway", *extra_args,
               "--upstream", f"{upstream}/v1", "--host", "127.0.0.1", "--port", str(port)]
    with tempfile.TemporaryFile("w+") as errors:
        process = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + ready_s
            while True:
                with contextlib.suppress(httpx.HTTPError):
                    if httpx.get(f"{url}/readyz", timeout=1).status_code == 200:
                        break
                if process.poll() is not None or time.monotonic() > deadline:
                    errors.seek(0)
                    raise RuntimeError(f"the gateway did not start:\n{errors.read()[-2000:]}")
                time.sleep(0.05)
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _shareable(gateway_args: str) -> str:
    """The gateway's flags for the report, without the API keys among them."""
    return re.sub(r"(--api-keys[= ]\s*)(\"[^\"]*\"|'[^']*'|\S+)", r"\1***", gateway_args)


def _share(text: str) -> float:
    value = float(text)
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError("a share must be at least 0 and below 1")
    return value


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="posteriorcache-compare",
        description="Measure a running OpenAI-compatible model server with and without the gateway.",
    )
    add_version_flag(p)
    p.add_argument("--base-url", required=True, help="the model server, e.g. http://localhost:8000")
    p.add_argument("--model", help="default: the first model the server lists")
    p.add_argument("--gateway-url", help="use this running gateway instead of starting one")
    p.add_argument(
        "--gateway-args", default="", metavar="ARGS",
        help='flags for the gateway it starts, e.g. --gateway-args="--max-concurrency 32"',
    )
    p.add_argument("--requests", type=_count, default=200, help="per run (default: 200)")
    p.add_argument("--rounds", type=_count, default=3, help="default: 3")
    p.add_argument(
        "--repeats", type=_share, nargs="+", default=[0.0, 0.3, 0.6], metavar="SHARE",
        help="shares of requests that repeat an earlier prompt (default: 0 0.3 0.6)",
    )
    p.add_argument("--concurrency", type=_count, default=16, help="requests at a time (default: 16)")
    p.add_argument("--max-tokens", type=_count, default=128)
    p.add_argument("--prefix-tokens", type=_count, default=512, help="shared system prompt length")
    p.add_argument("--unique-tokens", type=_count, default=64, help="length of each question")
    p.add_argument("--n-prefixes", type=_count, default=4, help="number of system prompts")
    p.add_argument(
        "--ignore-eos", action="store_true",
        help="always generate --max-tokens tokens, so runs do equal work (vLLM and SGLang)",
    )
    p.add_argument("--gpu-price", type=float, help="$ per hour, adds a cost column")
    p.add_argument("--hardware", help="for the report; read from nvidia-smi if the server is local")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("comparison"), help="directory for the results")
    return p


def main(argv: list[str] | None = None) -> None:
    """``posteriorcache-compare``: the gateway's effect on a real model server."""
    p = build_parser()
    args = p.parse_args(argv)
    runs_file = args.out / "runs.json"
    if runs_file.exists():
        p.error(f"{runs_file} holds earlier results; choose another --out")
    url = server_root(args.base_url)
    api_key = os.environ.get("OPENAI_API_KEY")
    try:
        models, version = probe(url, api_key)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Could not list the models of {url}: {exc}") from None
    if not (args.model or models):
        raise SystemExit("The server lists no models; name one with --model")

    plan = Plan(
        model=args.model or models[0],
        requests=args.requests,
        rounds=args.rounds,
        repeat_shares=sorted(set(args.repeats)),
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        prefix_tokens=args.prefix_tokens,
        unique_tokens=args.unique_tokens,
        n_prefixes=args.n_prefixes,
        seed=args.seed,
        api_key=api_key,
    )
    if args.ignore_eos:
        plan.extra_body["ignore_eos"] = True
    local = urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")
    started = "" if args.gateway_url else f"posteriorcache {__version__} {_shareable(args.gateway_args)}".strip()
    setup = {
        "model": plan.model,
        "hardware": args.hardware or (local_gpus() if local else "") or "not recorded",
        "server": version,
        "gateway": started or "already running",
        "date": time.strftime("%Y-%m-%d"),
        "gpu_price": args.gpu_price,
        **{k: getattr(plan, k) for k in
           ("requests", "rounds", "concurrency", "max_tokens", "prefix_tokens", "unique_tokens",
            "n_prefixes", "seed", "extra_body")},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    done: list[dict[str, Any]] = []
    total = 2 * plan.rounds * len(plan.repeat_shares)

    def on_run(run: dict[str, Any]) -> None:
        # Saved after every run: GPU time is too dear to lose to a late failure.
        done.append(run)
        runs_file.write_text(json.dumps({"setup": setup, "runs": done}, indent=1) + "\n")
        print(
            f"[{len(done)}/{total}] repeats={run['repeat_share']:.0%} {run['path']:<7} "
            f"done={run['completed']}/{run['num_prompts']} req/s={run['request_throughput']:.2f} "
            f"TTFT p50/p99={run['median_ttft_ms']:.0f}/{run['p99_ttft_ms']:.0f} ms",
            flush=True,
        )

    gateway = (
        contextlib.nullcontext(server_root(args.gateway_url))
        if args.gateway_url
        else running_gateway(url, api_key, shlex.split(args.gateway_args))
    )
    try:
        with gateway as gateway_url:
            asyncio.run(compare(plan, {DIRECT: url, GATEWAY: gateway_url}, on_run))
    except RuntimeError as exc:
        raise SystemExit(f"Stopped: {exc}") from None
    text = report(setup, done)
    (args.out / "report.md").write_text(text)
    print(f"\n{text}\nSaved to {args.out}/report.md and {runs_file}")


if __name__ == "__main__":
    main()
