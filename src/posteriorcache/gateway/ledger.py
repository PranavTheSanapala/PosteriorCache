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
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping

from .usage import FREE_OUTCOMES, usage_totals

Price = tuple[float, float]  # ($ per 1M input tokens, $ per 1M output tokens)
GROUP_FIELDS = ("tenant", "model", "bucket")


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

    def add(self, other: "LedgerRow") -> None:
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
    def from_dict(cls, d: Mapping) -> "LedgerRow":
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
    ) -> None:
        if bucket_s <= 0 or cap_window_s <= 0:
            raise ValueError("bucket_s and cap_window_s must be positive")
        if cap_window_s % bucket_s:
            raise ValueError("cap_window_s must be a whole number of buckets")
        self.prices = {m: (float(p[0]), float(p[1])) for m, p in (prices or {}).items()}
        self.default_price = (float(default_price[0]), float(default_price[1]))
        self.bucket_s, self.cap_window_s = bucket_s, cap_window_s
        self.caps = dict(caps or {})
        self.default_cap = default_cap
        self.clock, self.path = clock, path
        self.rows: dict[tuple[str, str, float], LedgerRow] = {}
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
        return math.floor(t / self.bucket_s) * self.bucket_s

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
        self.rows.setdefault(key, LedgerRow()).add(one)
        spent[tenant] = spent.get(tenant, 0.0) + one.billed_dollars
        totals.setdefault(tenant, LedgerRow()).add(one)
        if self.changed is not None:
            self.changed.add(key)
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
        and ``end`` select buckets that begin in [start, end)."""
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
            labels = dict(zip(group, key))
            if "bucket" in labels:
                labels["bucket_start"] = labels.pop("bucket")
                labels["bucket_end"] = labels["bucket_start"] + self.bucket_s
            data.append({**labels, **groups[key].as_dict()})
        return {"data": data, "totals": total.as_dict()}

    # persistence ----------------------------------------------------------
    def restore_row(self, key: tuple[str, str, float], row: LedgerRow) -> bool:
        """Put back a journaled row unless the ledger's own is as recent. Rows
        only ever grow, so the one with more requests is the later one."""
        mine = self.rows.get(key)
        if mine is not None and mine.requests >= row.requests:
            return False
        self.rows[key] = row
        self._window_start = self._totals = None
        return True

    def save(self, path: str | None = None) -> int:
        """Write every row to ``path`` (atomically); returns the row count."""
        path = path or self.path
        if path is None:
            raise ValueError("no ledger path")
        rows = [
            {"tenant": t, "model": m, "bucket": b, **r.as_dict()}
            for (t, m, b), r in sorted(self.rows.items())
        ]
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".ledger-")
        with os.fdopen(fd, "w") as f:
            json.dump({"version": 1, "bucket_s": self.bucket_s, "rows": rows}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return len(rows)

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
            self.rows.setdefault(key, LedgerRow()).add(LedgerRow.from_dict(d))
        self._window_start = self._totals = None
        return len(doc.get("rows", []))
