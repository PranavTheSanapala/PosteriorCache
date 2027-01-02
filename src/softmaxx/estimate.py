"""What would the gateway have saved? Replay your own request log and see.

``softmaxx-estimate requests.jsonl`` runs logged requests through the
gateway's own cache code, with the log's clock, and reports how many would
have been answered without the model. It calls no model and no server: nothing
leaves the machine.

The gateway only caches requests with ``temperature`` 0. Most logs have few of
those, so the report has a second column: the same log, had they all asked for
it. That shows what one changed setting is worth, or that it is worth nothing.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from .entrypoints import add_version_flag
from .gateway.ledger import SpendLedger, parse_prices
from .gateway.response_cache import ResponseCache, is_cacheable, request_key
from .gateway.semantic import SemanticCache
from .gateway.usage import FREE_OUTCOMES
from .requestlog import LoggedRequest, RequestLog, read_log


@dataclass(frozen=True)
class CacheSettings:
    """The gateway flags of the same names, with the gateway's defaults."""

    ttl: float = 3600.0
    max_entries: int = 10_000
    admission_threshold: float | None = None
    semantic_threshold: float | None = None


@dataclass
class Replay:
    outcomes: Counter[str] = field(default_factory=Counter)
    saved_tokens: int = 0
    saved_dollars: float = 0.0

    @property
    def answered(self) -> int:
        return sum(self.outcomes[o] for o in FREE_OUTCOMES)


def replay(
    requests: Sequence[LoggedRequest],
    settings: CacheSettings,
    dollars: Sequence[float],
    timed: bool = True,
    temperature_zero: bool = False,
) -> Replay:
    """Send ``requests``, in order, through the gateway's caches.

    An answer enters the cache when the logged call ended; an identical request
    before that joins the call, as in the gateway. Without times everything
    happens at once, so no entry ever expires."""
    now = 0.0
    cache = ResponseCache(
        settings.max_entries, settings.ttl, settings.admission_threshold, clock=lambda: now
    )
    semantic = (
        None if settings.semantic_threshold is None else SemanticCache(settings.semantic_threshold)
    )
    running: list[tuple[float, int, str, dict]] = []  # calls by the time they end
    in_flight: set[str] = set()
    result = Replay()
    for i, request in enumerate(requests):
        body = {**request.body, "temperature": 0} if temperature_zero else request.body
        arrival = (request.started or 0.0) if timed else 0.0
        while running and running[0][0] <= arrival:
            now, _, done, its_body = heapq.heappop(running)
            in_flight.discard(done)
            cache.put(done, {})
            if semantic is not None:
                semantic.put(its_body, {})
        now = arrival
        if not is_cacheable(body):
            result.outcomes["bypass"] += 1
            continue
        key = request_key(body)
        if cache.get(key) is not None:
            outcome = "hit"
        elif semantic is not None and semantic.get(body) is not None:
            outcome = "semantic"
        elif key in in_flight:
            outcome = "coalesced"
        else:
            outcome = "miss"
            in_flight.add(key)
            seconds = request.seconds if timed else 0.0
            heapq.heappush(running, (arrival + seconds, i, key, body))
        result.outcomes[outcome] += 1
        if outcome in FREE_OUTCOMES and not request.already_cached:
            result.saved_tokens += request.tokens
            result.saved_dollars += dollars[i]
    return result


@dataclass
class Estimate:
    requests: int
    skipped: dict[str, int]
    first: float | None
    last: float | None
    tokens: int
    tokens_estimated: int  # requests whose tokens the log does not have
    dollars: float | None  # None: neither the log nor the user gave a price
    unpriced: int  # requests without a price, counted as $0
    price_source: str | None
    already_cached: int
    uncached_because: dict[str, int]
    left_out: dict[str, int]
    settings: CacheSettings
    as_sent: Replay
    at_temperature_zero: Replay | None  # None: every request already was

    def as_dict(self) -> dict[str, Any]:
        out = {**vars(self), "settings": asdict(self.settings)}
        for name in ("as_sent", "at_temperature_zero"):
            column = getattr(self, name)
            if column is not None:
                out[name] = {"answered_without_model": column.answered, **vars(column)}
        return out


def _why_not_cached(body: dict[str, Any]) -> str | None:
    if is_cacheable(body):
        return None
    if body.get("n") not in (None, 1):
        return "several answers asked for (n)"
    return "no temperature set" if body.get("temperature") is None else "temperature above 0"


def estimate(
    log: RequestLog,
    settings: CacheSettings | None = None,
    model_prices: dict[str, tuple[float, float]] | None = None,
    price_per_mtok: float | None = None,
) -> Estimate:
    settings = settings or CacheSettings()
    requests = log.in_order()
    prices = SpendLedger(model_prices, (price_per_mtok or 0.0,) * 2)
    source: str | None = None
    unpriced = 0
    dollars = []
    for r in requests:
        cost: float | None
        if model_prices or price_per_mtok is not None:
            source = "your prices"
            model = str(r.body.get("model") or "")
            known = price_per_mtok is not None or prices.price_of(model) != (0.0, 0.0)
            cost = prices.cost(model, r.prompt_tokens, r.completion_tokens) if known else None
        else:
            cost = r.dollars
            if cost is not None:
                source = "the costs in the log"
        unpriced += cost is None and not r.already_cached
        dollars.append(0.0 if cost is None or r.already_cached else cost)
    reasons = Counter(why for r in requests if (why := _why_not_cached(r.body)))
    as_sent = replay(requests, settings, dollars, log.timed)
    zero = replay(requests, settings, dollars, log.timed, temperature_zero=True) if reasons else None
    times = [r.started for r in requests if r.started is not None] if log.timed else []
    paid = [r for r in requests if not r.already_cached]
    return Estimate(
        requests=len(requests),
        skipped=dict(log.skipped.most_common()),
        first=min(times, default=None),
        last=max(times, default=None),
        tokens=sum(r.tokens for r in paid),
        tokens_estimated=sum(not r.tokens_known for r in requests),
        dollars=sum(dollars) if source else None,
        unpriced=unpriced if source else 0,
        price_source=source,
        already_cached=len(requests) - len(paid),
        uncached_because=dict(reasons.most_common()),
        left_out=dict(log.left_out.most_common()),
        settings=settings,
        as_sent=as_sent,
        at_temperature_zero=zero,
    )


def _share(part: float, whole: float) -> str:
    return f"{part / whole:.1%}" if whole else "0.0%"


def _when(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%d %H:%M")


def _money(x: float) -> str:
    return f"${x:,.2f}" if x >= 1 or x == 0 else f"${x:.4f}"


def report(e: Estimate) -> str:
    out = [f"{e.requests:,} chat requests replayed"]
    if e.first is not None and e.last is not None:
        out[0] += f", {_when(e.first)} to {_when(e.last)} UTC"
    out += [f"  skipped: {n:,} {why}" for why, n in e.skipped.items()]
    if not e.requests:
        return "\n".join([*out, "Nothing to estimate from."])

    columns = [("as sent", e.as_sent)]
    if e.at_temperature_zero is not None:
        columns.append(("at temperature 0", e.at_temperature_zero))
    rows = [("", [name for name, _ in columns])]

    def row(label: str, cell: Any) -> None:
        rows.append((label, [cell(column) for _, column in columns]))

    row("answered without the model", lambda c: f"{c.answered:,} ({_share(c.answered, e.requests)})")
    row("  repeated, from the cache", lambda c: f"{c.outcomes['hit']:,}")
    row("  joined a call still running", lambda c: f"{c.outcomes['coalesced']:,}")
    if e.settings.semantic_threshold is not None:
        row("  reworded, semantic cache", lambda c: f"{c.outcomes['semantic']:,}")
    row("tokens saved", lambda c: f"{c.saved_tokens:,} ({_share(c.saved_tokens, e.tokens)})")
    if e.dollars is not None:
        row(
            f"cost saved, of {_money(e.dollars)}",
            lambda c: f"{_money(c.saved_dollars)} ({_share(c.saved_dollars, e.dollars or 0)})",
        )
    left = max(len(label) for label, _ in rows)
    widths = [max(len(cells[i]) for _, cells in rows) for i in range(len(columns))]
    out.append("")
    for label, cells in rows:
        padded = (c.rjust(w) for c, w in zip(cells, widths, strict=True))
        out.append("  ".join([label.ljust(left), *padded]).rstrip())
    out += ["", "What this rests on:", *(f"- {line}" for line in assumptions(e))]
    return "\n".join(out)


def assumptions(e: Estimate) -> list[str]:
    s = e.settings
    out = []
    if e.uncached_because:
        n = sum(e.uncached_because.values())
        why = ", ".join(f"{count:,} {reason}" for reason, count in e.uncached_because.items())
        out.append(
            f"The gateway caches only requests with temperature 0. {n:,} here would pass through "
            f"({why}). The second column is what you would get by setting it to 0, which makes "
            "answers less varied and which some reasoning models refuse."
        )
    if e.first is None:
        out.append(
            "Not every request has a time, so they were taken in file order and no cached answer "
            "expired. Real savings are lower if repeats are further apart than --ttl."
        )
    else:
        out.append(f"A cached answer is served for {s.ttl:g} seconds (--ttl), by the log's own clock.")
    out.append(
        f"One gateway that starts empty and keeps {s.max_entries:,} answers (--max-entries), "
        "shared by all your users."
    )
    if s.semantic_threshold is not None:
        out.append(
            "Reworded questions are matched by spelling, and some of those answers are wrong: on "
            "real questions 4.5% of what the cache served, at 0.85 (docs/results/semantic-real.md). "
            "Two questions that differ only in a number, such as an order number, can match, so "
            "this column can look far better than it is."
        )
    if e.tokens_estimated:
        out.append(
            f"{e.tokens_estimated:,} requests have no token counts in the log. Theirs are guessed "
            "at four characters a token, without the answer if the log lacks it."
        )
    if e.dollars is None:
        out.append("No prices: add --price-per-mtok or --model-prices to see dollars.")
    else:
        line = f"Dollars are from {e.price_source}."
        if e.unpriced:
            line += f" {e.unpriced:,} requests have none and count as $0."
        if e.price_source == "your prices":
            line += " Discounts for prompt caching are not taken off, so the saving may be smaller."
        out.append(line)
    if e.already_cached:
        out.append(
            f"{e.already_cached:,} requests were already answered by a cache you have; nothing more "
            "is saved on them."
        )
    if e.left_out:
        names = ", ".join(sorted(e.left_out)[:8]) + (", ..." if len(e.left_out) > 8 else "")
        out.append(
            f"Fields taken for the logger's own, not part of the request: {names}. If one of them "
            "is sent to the model, put the request under a \"request\" key."
        )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="softmaxx-estimate",
        description="Replay a log of LLM requests and report what the gateway's cache would have "
        "saved. Runs offline: no model is called and nothing leaves this machine.",
    )
    add_version_flag(p)
    default = CacheSettings()
    p.add_argument(
        "log", nargs="+",
        help="JSON lines, .gz too, - for stdin: chat request bodies, OpenAI batch files, LiteLLM "
        "or Helicone logs",
    )
    p.add_argument("--ttl", type=float, default=default.ttl, help="as in softmaxx-gateway (3600 s)")
    p.add_argument(
        "--max-entries", type=int, default=default.max_entries, help="as in softmaxx-gateway (10000)"
    )
    p.add_argument("--admission-threshold", type=float, default=None, help="as in softmaxx-gateway (off)")
    p.add_argument(
        "--semantic-threshold", type=float, default=None,
        help="also match reworded questions by spelling, as in softmaxx-gateway (off)",
    )
    p.add_argument("--price-per-mtok", type=float, default=None, help="$ per 1M tokens, any model")
    p.add_argument(
        "--model-prices", type=parse_prices, default=None,
        help="$ per 1M tokens as model=input/output, comma list, matched by longest prefix",
    )
    p.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = p.parse_args(argv)
    try:
        log = read_log(args.log, sys.stdin)
    except (OSError, UnicodeDecodeError) as exc:
        p.error(f"cannot read the log: {exc}")
    settings = CacheSettings(
        args.ttl, args.max_entries, args.admission_threshold, args.semantic_threshold
    )
    result = estimate(log, settings, args.model_prices, args.price_per_mtok)
    print(json.dumps(result.as_dict(), indent=2) if args.json else report(result))
    if not result.requests:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
