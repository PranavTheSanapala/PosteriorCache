"""What months of spend history cost, with and without daily folding.

50 tenants on 3 models, every one of them active every hour, for up to a year.
``hourly`` keeps a row per hour forever; ``folded`` keeps 31 days of hours and
one row per day before that (the gateway's default). Both hold the same spend.

    python benchmarks/ledger_history.py          # ~70 s
"""

from __future__ import annotations

import argparse
import asyncio
import os
import tempfile
import time

from ledger_journal import MODELS, TENANTS, USAGE, history, worst_token_delay

from posteriorcache.gateway.ledger import SpendLedger
from posteriorcache.gateway.ledger_journal import LedgerJournal


def timed(fn) -> tuple[float, object]:
    start = time.perf_counter()
    out = fn()
    return time.perf_counter() - start, out


def restart(days: int, hourly_days: int | None) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ledger.json")
        ledger = history(days, path)
        ledger.hourly_days = hourly_days
        ledger.compact()
        save, rows = timed(ledger.save)
        fresh = SpendLedger(path=path, hourly_days=hourly_days)
        load, _ = timed(fresh.load)
        assert fresh.query()["totals"]["requests"] == days * 24 * TENANTS * MODELS * 40
        report, _ = timed(lambda: fresh.query(tenant="team-1"))
        name = "hourly" if hourly_days is None else "folded"
        return (
            f"| {days} | {name} | {rows:,} | {os.path.getsize(path) / 1e6:.1f} MB "
            f"| {save:.2f} s | {load:.2f} s | {report * 1e3:.0f} ms |"
        )


async def daily_fold(hourly_days: int) -> str:
    """The first fold after midnight on a gateway that has been up for months."""
    with tempfile.TemporaryDirectory() as tmp:
        ledger = history(365, os.path.join(tmp, "ledger.json"))
        ledger.hourly_days = hourly_days + 1
        ledger.compact()
        ledger.hourly_days, ledger._compacted_for = hourly_days, 0.0
        journal = LedgerJournal(ledger, interval_s=None)
        ledger.changed = set()
        for t in range(TENANTS):
            ledger.record(f"team-{t}", "model-0", "miss", USAGE)
        await journal.flush()
        took, worst = await worst_token_delay(journal.compact)
        assert journal.folds == 1
        return f"{took:.2f} s on a worker thread, worst token delay {worst * 1e3:.0f} ms"


def scrape(days: int) -> str:
    ledger = history(days, "")
    names = ledger.tenants()
    scan, _ = timed(lambda: [ledger.query(tenant=t, group_by=()) for t in names])
    total, _ = timed(lambda: [ledger.totals(t) for t in ledger.tenants()])
    return f"| {days} | {len(ledger.rows):,} | {scan * 1e3:,.0f} ms | {total * 1e3:.1f} ms |"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=int, nargs="+", default=[90, 365])
    p.add_argument("--hourly-days", type=int, default=31)
    args = p.parse_args()
    print("| Days | Kept | Rows | File | Save (shutdown) | Load (startup) | One /v1/usage |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for days in args.days:
        for hourly_days in (None, args.hourly_days):
            print(restart(days, hourly_days), flush=True)
    print(f"\nDaily fold while serving, 365 days of history: {asyncio.run(daily_fold(args.hourly_days))}")
    print("\n| Days | Rows | One scrape, summing rows | One scrape, running totals |")
    print("| ---: | ---: | ---: | ---: |")
    for days in args.days[:1]:
        print(scrape(days), flush=True)


if __name__ == "__main__":
    main()
