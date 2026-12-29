"""Per-tenant spend ledger and dollar budgets.

Token budgets (:mod:`.tenants`) protect the backend minute by minute; finance
teams think in dollars per day per team. :class:`SpendLedger` keeps what each
tenant spent, bucketed by time and model:

* backend tokens are priced per model with separate input/output rates
  (``{"gpt-4o": (2.50, 10.00)}`` in $ per 1M tokens), matched exactly or by
  the longest model-name prefix, so ``gpt-4o`` also prices
  ``gpt-4o-2024-08-06``;
* answers served from a cache (hit, semantic, coalesced) bill nothing; their
  tokens are booked as *saved* dollars instead, so a tenant sees what the
  gateway saved it;
* an optional cap per tenant (``daily dollars``) refuses backend-bound
  requests once the current window's spend reaches it, with a
  ``Retry-After`` that points at the window reset. Cache answers stay free and
  keep flowing past the cap, like the token budget.

Windows are fixed and aligned to the epoch (UTC midnight for the default
86,400 s window), the way provider budgets reset. The spend that crosses the
cap is charged after the response, so a tenant can overdraw by one request.

The ledger can be persisted to a JSON file (written atomically) so spend
survives restarts; otherwise a deploy would reset every budget. While the
gateway runs, :mod:`.ledger_journal` appends the rows that changed to a journal
next to that file, so a crash does not reset them either.

With ``hourly_days`` set, rows older than that many days are folded into one
row per tenant, model and UTC day (:meth:`SpendLedger.compact`), so the
history stays small without forgetting a cent of it.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field

from .snapshot_file import Snapshot, write_snapshot
from .usage import FREE_OUTCOMES, usage_totals

Price = tuple[float, float]  # ($ per 1M input tokens, $ per 1M output tokens)
GROUP_FIELDS = ("tenant", "model", "bucket")
DAY_S = 86400.0


def parse_prices(value: str | dict) -> dict[str, Price]:
    """``model=in/out,...`` (or a config table of ``model = [in, out]``)."""
    if isinstance(value, dict):
        return {m: (float(p[0]), float(p[1])) for m, p in value.items()}
    out = {}
    for item in value.split(","):
        if not item.strip():
            continue
        model, _, price = item.partition("=")
        pin, _, pout = price.partition("/")
        out[model.strip()] = (float(pin), float(pout or pin))
    return out


class SpendCapExceeded(Exception):
    """A tenant spent its dollar cap for the current window."""

    def __init__(self, tenant: str, spent: float, cap: float, retry_after: float):
        super().__init__(f"{tenant}: spent ${spent:.4f} of ${cap:.4f}")
        self.tenant, self.spent, self.cap, self.retry_after = tenant, spent, cap, retry_after


@dataclass
class LedgerRow:
    requests: int = 0
    billed_input_tokens: int = 0
    billed_output_tokens: int = 0
    saved_tokens: int = 0
    billed_dollars: float = 0.0
    saved_dollars: float = 0.0
    outcomes: dict[str, int] = field(default_factory=dict)

    def add(self, other: LedgerRow) -> None:
        self.requests += other.requests
        self.billed_input_tokens += other.billed_input_tokens
        self.billed_output_tokens += other.billed_output_tokens
        self.saved_tokens += other.saved_tokens
        self.billed_dollars += other.billed_dollars
        self.saved_dollars += other.saved_dollars
        for k, v in other.outcomes.items():
            self.outcomes[k] = self.outcomes.get(k, 0) + v

    def as_dict(self) -> dict:
        return {
            "requests": self.requests,
            "billed_input_tokens": self.billed_input_tokens,
            "billed_output_tokens": self.billed_output_tokens,
            "saved_tokens": self.saved_tokens,
            "billed_dollars": round(self.billed_dollars, 8),
            "saved_dollars": round(self.saved_dollars, 8),
            "outcomes": dict(sorted(self.outcomes.items())),
        }

    @classmethod
    def from_dict(cls, d: Mapping) -> LedgerRow:
        return cls(
            requests=int(d.get("requests", 0)),
            billed_input_tokens=int(d.get("billed_input_tokens", 0)),
            billed_output_tokens=int(d.get("billed_output_tokens", 0)),
            saved_tokens=int(d.get("saved_tokens", 0)),
            billed_dollars=float(d.get("billed_dollars", 0.0)),
            saved_dollars=float(d.get("saved_dollars", 0.0)),
            outcomes={str(k): int(v) for k, v in (d.get("outcomes") or {}).items()},
        )


class SpendLedger:
    """Dollars billed and saved per (tenant, model, time bucket)."""

    def __init__(
        self,
        prices: Mapping[str, Price] | None = None,
        default_price: Price = (0.0, 0.0),
        bucket_s: float = 3600.0,
        cap_window_s: float = 86400.0,
        caps: Mapping[str, float] | None = None,
        default_cap: float | None = None,
        clock: Callable[[], float] = time.time,
        path: str | None = None,
        hourly_days: int | None = None,
    ) -> None:
        if bucket_s <= 0 or cap_window_s <= 0:
            raise ValueError("bucket_s and cap_window_s must be positive")
        if cap_window_s % bucket_s:
            raise ValueError("cap_window_s must be a whole number of buckets")
        if hourly_days is not None and (hourly_days < 1 or DAY_S % bucket_s):
            raise ValueError("hourly_days must be at least 1, with a whole number of buckets per day")
        self.prices = {m: (float(p[0]), float(p[1])) for m, p in (prices or {}).items()}
        self.default_price = (float(default_price[0]), float(default_price[1]))
        self.bucket_s, self.cap_window_s = bucket_s, cap_window_s
        self.caps = dict(caps or {})
        self.default_cap = default_cap
        self.clock, self.path = clock, path
        self.hourly_days = hourly_days
        # Rows are replaced, never changed in place, so a list of them is a
        # snapshot that can be written while the ledger keeps booking.
        self.rows: dict[tuple[str, str, float], LedgerRow] = {}
        # Every row that begins before this covers a whole UTC day.
        self.rolled_until = -math.inf
        self._compacted_for = -math.inf
        self.refused = 0
        # Keys of rows changed since a journal last collected them; ``None``
        # while nobody is keeping a journal.
        self.changed: set[tuple[str, str, float]] | None = None
        # Running spend of the current cap window, so a cap check does not
        # scan the ledger's whole history. ``None`` means "recount".
        self._window_start: float | None = None
        self._window_spent: dict[str, float] = {}
        # Running all-time totals per tenant, for /stats and /metrics
        # (``None``: recount, as after loading rows).
        self._totals: dict[str, LedgerRow] | None = {}

    # pricing --------------------------------------------------------------
    def price_of(self, model: str) -> Price:
        if model in self.prices:
            return self.prices[model]
        best = max((m for m in self.prices if model.startswith(m)), key=len, default=None)
        return self.prices[best] if best is not None else self.default_price

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        pin, pout = self.price_of(model)
        return (input_tokens * pin + output_tokens * pout) / 1e6

    # recording ------------------------------------------------------------
    def _bucket(self, t: float) -> float:
        # A clock that stepped back far enough must not reopen a folded day.
        return max(math.floor(t / self.bucket_s) * self.bucket_s, self.rolled_until)

    def _merge(self, key: tuple[str, str, float], row: LedgerRow) -> None:
        merged = LedgerRow()
        if key in self.rows:
            merged.add(self.rows[key])
        merged.add(row)
        self.rows[key] = merged

    def record(self, tenant: str, model: str | None, outcome: str, usage: dict | None) -> LedgerRow:
        """Book one answered request; returns its own row (what it cost)."""
        model = model or "unknown"
        prompt, completion, _ = usage_totals(usage)
        dollars = self.cost(model, prompt, completion)
        one = LedgerRow(requests=1, outcomes={outcome: 1})
        if outcome in FREE_OUTCOMES:
            one.saved_tokens, one.saved_dollars = prompt + completion, dollars
        else:
            one.billed_input_tokens, one.billed_output_tokens = prompt, completion
            one.billed_dollars = dollars
        now = self.clock()
        spent, totals = self._spent_in_window(now), self._all_time()
        key = (tenant, model, self._bucket(now))
        self._merge(key, one)
        spent[tenant] = spent.get(tenant, 0.0) + one.billed_dollars
        totals.setdefault(tenant, LedgerRow()).add(one)
        if self.changed is not None:
            self.changed.add(key)
        if self.path is None:
            self.compact()  # with a file, the journal decides when
        return one

    # budgets --------------------------------------------------------------
    def cap_of(self, tenant: str) -> float | None:
        return self.caps.get(tenant, self.default_cap)

    def window(self, now: float | None = None) -> tuple[float, float]:
        now = self.clock() if now is None else now
        start = math.floor(now / self.cap_window_s) * self.cap_window_s
        return start, start + self.cap_window_s

    def _spent_in_window(self, now: float) -> dict[str, float]:
        """Billed dollars per tenant in the window of ``now``: kept as a running
        total, recounted only when the window rolls over or rows are loaded."""
        start, _ = self.window(now)
        if start != self._window_start:
            totals: dict[str, float] = {}
            for (t, _, b), row in self.rows.items():
                if b >= start:
                    totals[t] = totals.get(t, 0.0) + row.billed_dollars
            self._window_start, self._window_spent = start, totals
        return self._window_spent

    def spent(self, tenant: str) -> float:
        """Dollars ``tenant`` was billed in the current cap window."""
        return self._spent_in_window(self.clock()).get(tenant, 0.0)

    def check_cap(self, tenant: str) -> None:
        """Refuse a backend-bound request once the window's spend hits the cap."""
        cap = self.cap_of(tenant)
        if cap is None:
            return
        spent = self.spent(tenant)
        if spent >= cap:
            self.refused += 1
            now = self.clock()
            raise SpendCapExceeded(tenant, spent, cap, self.window(now)[1] - now)

    def budget(self, tenant: str) -> dict:
        start, end = self.window()
        cap, spent = self.cap_of(tenant), self.spent(tenant)
        out = {"window_start": start, "window_end": end, "spent_dollars": round(spent, 8), "cap_dollars": cap}
        if cap is not None:
            out["remaining_dollars"] = round(max(0.0, cap - spent), 8)
        return out

    def quote(
        self,
        tenant: str,
        model: str | None,
        input_tokens: int,
        max_output_tokens: int | None,
        cached: bool = False,
    ) -> dict:
        """What one request would cost ``tenant`` if sent now, without booking it.

        A cached answer bills nothing (its list price is reported as saved).
        Otherwise the input is priced exactly and the output at its bound,
        ``max_output_tokens`` (``None`` leaves the bound unknown). Caps are
        soft, as in :meth:`check_cap`: a backend-bound request is refused only
        once the window's spend has reached the cap (``refused``), but one that
        could finish past the cap says so (``may_exceed_cap``)."""
        model = model or "unknown"
        pin, pout = self.price_of(model)
        list_in = input_tokens * pin / 1e6
        list_out = None if max_output_tokens is None else max_output_tokens * pout / 1e6
        list_max = None if list_out is None else list_in + list_out
        budget = self.budget(tenant)
        cap, spent = budget["cap_dollars"], self.spent(tenant)
        if cached:
            billed_min = billed_max = 0.0
        else:
            billed_min, billed_max = list_in, list_max
        refused = not cached and cap is not None and spent >= cap
        if cap is None or cached:
            may_exceed = False
        elif billed_max is None:
            may_exceed = None if spent + billed_min <= cap else True
        else:
            may_exceed = spent + billed_max > cap

        def r(x: float | None) -> float | None:
            return None if x is None else round(x, 8)

        return {
            "model": model,
            "input_tokens": input_tokens,
            "max_output_tokens": max_output_tokens,
            "price_per_mtok": {"input": pin, "output": pout},
            "billed_dollars": {"min": r(billed_min), "max": r(billed_max)},
            "saved_dollars": {"min": r(list_in), "max": r(list_max)} if cached else {"min": 0.0, "max": 0.0},
            "refused": refused,
            "may_exceed_cap": may_exceed,
            "budget": budget,
        }

    # queries --------------------------------------------------------------
    def _all_time(self) -> dict[str, LedgerRow]:
        if self._totals is None:
            self._totals = {}
            for (t, _, _), row in self.rows.items():
                self._totals.setdefault(t, LedgerRow()).add(row)
        return self._totals

    def tenants(self) -> list[str]:
        return sorted(self._all_time())

    def totals(self, tenant: str) -> dict:
        """Everything ``tenant`` ever booked, without scanning the history."""
        return self._all_time().get(tenant, LedgerRow()).as_dict()

    def query(
        self,
        tenant: str | None = None,
        start: float | None = None,
        end: float | None = None,
        group_by: Iterable[str] = ("model",),
    ) -> dict:
        """Rows grouped by any of tenant/model/bucket, plus totals. ``start``
        and ``end`` select buckets that begin in [start, end); a day folded by
        :meth:`compact` is one bucket that begins at its midnight."""
        group = tuple(group_by)
        bad = [g for g in group if g not in GROUP_FIELDS]
        if bad:
            raise ValueError(f"group_by must be among {GROUP_FIELDS}, not {bad}")
        groups: dict[tuple, LedgerRow] = {}
        total = LedgerRow()
        for (t, m, b), row in self.rows.items():
            if tenant is not None and t != tenant:
                continue
            if (start is not None and b < start) or (end is not None and b >= end):
                continue
            values = {"tenant": t, "model": m, "bucket": b}
            key = tuple(values[g] for g in group)
            groups.setdefault(key, LedgerRow()).add(row)
            total.add(row)
        data = []
        for key in sorted(groups):
            labels = dict(zip(group, key, strict=True))
            if "bucket" in labels:
                labels["bucket_start"] = labels.pop("bucket")
                labels["bucket_end"] = labels["bucket_start"] + (
                    DAY_S if labels["bucket_start"] < self.rolled_until else self.bucket_s
                )
            data.append({**labels, **groups[key].as_dict()})
        return {"data": data, "totals": total.as_dict()}

    # history --------------------------------------------------------------
    def _roll(self, until: float) -> int:
        """Fold every row that begins before ``until`` (a UTC midnight) into its
        day; returns how many rows that removed."""
        before = len(self.rows)
        days: dict[tuple[str, str, float], LedgerRow] = {}
        for key in [k for k in self.rows if k[2] < until and k[2] % DAY_S]:
            tenant, model, bucket = key
            day = (tenant, model, math.floor(bucket / DAY_S) * DAY_S)
            days.setdefault(day, LedgerRow()).add(self.rows.pop(key))
        for day, row in days.items():
            self._merge(day, row)
        self.rolled_until = max(self.rolled_until, until)
        return before - len(self.rows)

    def compact(self) -> int:
        """Fold rows older than ``hourly_days`` into daily ones; returns how many
        rows that removed. Totals, caps and per-day sums are unchanged. Does
        nothing but one comparison until the next UTC day."""
        if self.hourly_days is None:
            return 0
        now = self.clock()
        cutoff = min(now - self.hourly_days * DAY_S, self.window(now)[0])
        cutoff = math.floor(cutoff / DAY_S) * DAY_S
        if cutoff <= self._compacted_for or not self.rows:
            return 0
        # Never past the last day with spend (a clock far in the future would
        # otherwise close days still to come) nor a row the journal has yet to
        # write under its hourly key.
        limits = [cutoff, max(b for _, _, b in self.rows), *(b for _, _, b in self.changed or ())]
        until = math.floor(min(limits) / DAY_S) * DAY_S
        if until == cutoff:
            self._compacted_for = cutoff
        return self._roll(until) if until > self.rolled_until else 0

    # persistence ----------------------------------------------------------
    def restore_row(self, key: tuple[str, str, float], row: LedgerRow) -> bool:
        """Put back a journaled row unless the ledger's own is as recent. Rows
        only ever grow, so the one with more requests is the later one. A row
        from a folded day is already part of that day's."""
        if key[2] < self.rolled_until:
            return False
        mine = self.rows.get(key)
        if mine is not None and mine.requests >= row.requests:
            return False
        self.rows[key] = row
        self._window_start = self._totals = None
        return True

    def snapshot(self) -> Snapshot:
        """The ledger as of now, as the lines of one JSON document. Capturing
        it is quick; the lines can be written on another thread."""
        rows = list(self.rows.items())
        head: dict = {"version": 1, "bucket_s": self.bucket_s}
        if self.rolled_until > -math.inf:
            head["rolled_until"] = self.rolled_until

        def lines() -> Iterator[str]:
            yield json.dumps(head)[:-1] + ', "rows": ['
            for i, ((t, m, b), row) in enumerate(rows, 1):
                line = json.dumps({"tenant": t, "model": m, "bucket": b, **row.as_dict()})
                yield line + "," if i < len(rows) else line
            yield "]}"

        return Snapshot(len(rows), lines())

    def save(self, path: str | None = None) -> int:
        """Write every row to ``path`` (atomically); returns the row count."""
        path = path or self.path
        if path is None:
            raise ValueError("no ledger path")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        return write_snapshot(path, self.snapshot(), fsync=True)

    def load(self, path: str | None = None) -> int:
        """Merge a saved ledger into this one; returns rows read (0 if absent)."""
        path = path or self.path
        if path is None or not os.path.exists(path):
            return 0
        with open(path) as f:
            doc = json.load(f)
        if float(doc.get("bucket_s", self.bucket_s)) != self.bucket_s:
            raise ValueError("saved ledger uses a different bucket size")
        for d in doc.get("rows", []):
            key = (str(d["tenant"]), str(d["model"]), float(d["bucket"]))
            self._merge(key, LedgerRow.from_dict(d))
        rolled_until = max(self.rolled_until, float(doc.get("rolled_until", -math.inf)))
        if rolled_until > -math.inf:
            self._roll(rolled_until)  # either side may still have hours of a folded day
        self._window_start = self._totals = None
        return len(doc.get("rows", []))
