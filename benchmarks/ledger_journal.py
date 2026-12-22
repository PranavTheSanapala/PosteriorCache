"""What it costs to keep the spend ledger safe from a crash.

A gateway with some months of spend history saves it every few seconds while
an open stream wants to send a token every 20 ms. ``rewrite`` writes the whole
ledger on the event loop (what the shutdown save does), ``journal`` appends
only the rows that changed. The cap check is timed on the same history, against
the full scan it used to do.

    python benchmarks/ledger_journal.py          # ~45 s
"""

from __future__ import annotations

import argparse
import asyncio
import os
import tempfile
import time

from posteriorcache.gateway.ledger import LedgerRow, SpendLedger
from posteriorcache.gateway.ledger_journal import LedgerJournal

TENANTS, MODELS = 50, 3
TOKEN_S = 0.02
USAGE = {"prompt_tokens": 800, "completion_tokens": 200}


def history(days: int, path: str) -> SpendLedger:
    ledger = SpendLedger(default_price=(2.5, 10.0), default_cap=1e9, path=path)
    now = time.time()
    for h in range(days * 24):
        for t in range(TENANTS):
            for m in range(MODELS):
                key = (f"team-{t}", f"model-{m}", ledger._bucket(now - h * 3600))
                row = LedgerRow(40, 32_000, 8_000, 9_000, 0.16, 0.04, {"miss": 32, "hit": 8})
                ledger.restore_row(key, row)
    return ledger


async def worst_token_delay(save) -> tuple[float, float]:
    """(seconds the save took, latest a token went out while it ran)"""
    done = False
    worst = 0.0

    async def stream() -> None:
        nonlocal worst
        due = time.perf_counter()
        while not done:
            due += TOKEN_S
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            late = time.perf_counter() - due
            worst = max(worst, late)
            due = max(due, time.perf_counter() - TOKEN_S)

    task = asyncio.create_task(stream())
    await asyncio.sleep(0.1)
    worst = 0.0
    start = time.perf_counter()
    await save()
    took = time.perf_counter() - start
    await asyncio.sleep(0.05)
    done = True
    await task
    return took, worst


async def run(days: int, saves: int) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ledger.json")
        ledger = history(days, path)
        journal = LedgerJournal(ledger, interval_s=None)
        ledger.changed = set()

        def traffic() -> None:  # one flush interval: every tenant is active
            for t in range(TENANTS):
                for m in range(MODELS):
                    ledger.record(f"team-{t}", f"model-{m}", "miss", USAGE)

        async def rewrite() -> None:
            ledger.save()

        async def flush() -> None:
            await journal.flush()

        rows = []
        for name, save, file in (("rewrite", rewrite, path), ("journal", flush, journal.path)):
            took, worst, written = [], [], []
            for _ in range(saves):
                traffic()
                before = os.path.getsize(file) if name == "journal" and os.path.exists(file) else 0
                a, b = await worst_token_delay(save)
                took.append(a)
                worst.append(b)
                written.append(os.path.getsize(file) - before)
            rows.append(
                f"| {days} | {len(ledger.rows):,} | {name} | {sorted(took)[saves // 2] * 1e3:,.1f} ms "
                f"| {max(worst) * 1e3:,.1f} ms | {sorted(written)[saves // 2] / 1e3:,.0f} KB |"
            )
        return rows


def cap_check(days: int) -> str:
    ledger = history(days, "")
    start = time.perf_counter()
    for _ in range(10):
        since, _ = ledger.window()
        sum(r.billed_dollars for (t, _, b), r in ledger.rows.items() if t == "team-1" and b >= since)
    scan = (time.perf_counter() - start) / 10
    ledger.check_cap("team-1")  # the one recount of the window
    start = time.perf_counter()
    for _ in range(10_000):
        ledger.check_cap("team-1")
    total = (time.perf_counter() - start) / 10_000
    return f"| {days} | {len(ledger.rows):,} | {scan * 1e3:.2f} ms | {total * 1e6:.1f} us |"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=int, nargs="+", default=[1, 30, 90])
    p.add_argument("--saves", type=int, default=5)
    args = p.parse_args()
    print("| Days of history | Rows | Save | Takes (median) | Worst token delay | Written per save |")
    print("| ---: | ---: | --- | ---: | ---: | ---: |")
    for days in args.days:
        print("\n".join(asyncio.run(run(days, args.saves))), flush=True)
    print("\n| Days of history | Rows | Cap check, full scan | Cap check, running total |")
    print("| ---: | ---: | ---: | ---: |")
    for days in args.days:
        print(cap_check(days), flush=True)


if __name__ == "__main__":
    main()
