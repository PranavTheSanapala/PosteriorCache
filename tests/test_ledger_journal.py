import asyncio
import json
import os

import pytest

from posteriorcache.gateway.ledger import SpendCapExceeded, SpendLedger
from posteriorcache.gateway.ledger_journal import LedgerJournal


def usage(prompt: int, completion: int = 0) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion}


def make(tmp_path, t=10.0, **kw):
    ledger = SpendLedger(
        default_price=(1.0, 1.0), clock=lambda: t, path=str(tmp_path / "ledger.json"), **kw
    )
    return ledger, LedgerJournal(ledger, interval_s=3600)


def restart(tmp_path, **kw):
    """Start a fresh process on whatever files the last one left."""
    ledger, journal = make(tmp_path, **kw)
    asyncio.run(journal.start())
    return ledger, journal


def test_crash_keeps_flushed_spend_and_the_cap(tmp_path):
    async def crash():
        ledger, journal = make(tmp_path)
        await journal.start()
        ledger.record("a", "m", "miss", usage(400_000))
        ledger.record("a", "m", "hit", usage(100_000))
        assert await journal.flush() == 1
        ledger.record("a", "m", "miss", usage(600_000))
        ledger.record("b", "m", "miss", usage(5))
        assert await journal.flush() == 2
        assert await journal.flush() == 0  # nothing changed, nothing written
        ledger.record("b", "m", "miss", usage(5))  # never flushed: lost
        return ledger.query(tenant="a")

    before = asyncio.run(crash())
    assert not (tmp_path / "ledger.json").exists()
    assert os.stat(tmp_path / "ledger.json.journal").st_mode & 0o777 == 0o600
    ledger, journal = restart(tmp_path, default_cap=1.0)
    assert ledger.query(tenant="a") == before
    assert ledger.query(tenant="b")["totals"]["requests"] == 1
    with pytest.raises(SpendCapExceeded):
        ledger.check_cap("a")
    assert journal.stats()["replayed_rows"] == 2
    # The journal was folded into the main file.
    assert (tmp_path / "ledger.json").exists() and not (tmp_path / "ledger.json.journal").exists()


def test_crash_between_saving_and_dropping_the_journal_counts_nothing_twice(tmp_path):
    async def run():
        ledger, journal = make(tmp_path)
        await journal.start()
        ledger.record("a", "m", "miss", usage(100))
        await journal.flush()
        ledger.record("a", "m", "miss", usage(100))
        ledger.save()  # the main file is ahead of the journal, which is still there

    asyncio.run(run())
    ledger, journal = restart(tmp_path)
    assert ledger.query()["totals"]["requests"] == 2
    assert journal.stats()["replayed_rows"] == 0


def test_half_written_last_line_is_skipped(tmp_path):
    async def run():
        ledger, journal = make(tmp_path)
        await journal.start()
        ledger.record("a", "m", "miss", usage(100))
        await journal.flush()

    asyncio.run(run())
    path = tmp_path / "ledger.json.journal"
    whole = path.read_text()
    for cut in range(1, len(whole.splitlines()[1])):
        path.write_text(whole + whole.splitlines()[1][:cut])
        ledger, _ = make(tmp_path)
        LedgerJournal(ledger).replay()
        assert ledger.query()["totals"]["requests"] == 1


def test_superseded_lines_are_dropped(tmp_path):
    async def run():
        ledger, journal = make(tmp_path)
        journal.rewrite_slack = 10
        await journal.start()
        for _ in range(100):
            ledger.record("a", "m", "miss", usage(1))
            await journal.flush()
            assert len((tmp_path / "ledger.json.journal").read_text().splitlines()) <= 16
        assert journal.stats()["rewrites"] > 0

    asyncio.run(run())
    assert restart(tmp_path)[0].query()["totals"]["requests"] == 100


def test_failed_flush_is_retried_without_corrupting_the_journal(tmp_path, monkeypatch):
    async def run():
        ledger, journal = make(tmp_path)
        await journal.start()
        ledger.record("a", "m", "miss", usage(1))
        await journal.flush()

        def disk_full(lines):
            with open(journal.path, "a") as f:
                f.write(lines[0][:20])
            raise OSError(28, "No space left on device")

        ledger.record("b", "m", "miss", usage(1))
        with monkeypatch.context() as m:
            m.setattr(journal, "_append", disk_full)
            assert await journal.flush() == 0
        assert journal.failures == 1
        ledger.record("c", "m", "miss", usage(1))
        assert await journal.flush() == 2  # b again, and c
        for line in open(journal.path):
            json.loads(line)

    asyncio.run(run())
    assert restart(tmp_path)[0].tenants() == ["a", "b", "c"]


def test_unwritable_main_file_leaves_the_spend_in_the_journal(tmp_path, monkeypatch):
    async def run():
        ledger, journal = make(tmp_path)
        await journal.start()
        ledger.record("a", "m", "miss", usage(1))

        def refuse():
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(ledger, "save", refuse)
        await journal.stop()

    asyncio.run(run())
    assert restart(tmp_path)[0].tenants() == ["a"]


def test_periodic_flush_and_clean_stop(tmp_path):
    async def run():
        ledger, _ = make(tmp_path)
        journal = LedgerJournal(ledger, interval_s=0.01)
        await journal.start()
        ledger.record("a", "m", "miss", usage(1))
        for _ in range(1000):
            if journal.flushes:
                break
            await asyncio.sleep(0.005)
        assert os.path.exists(journal.path)
        ledger.record("a", "m", "miss", usage(1))
        await journal.stop()
        assert not os.path.exists(journal.path)

    asyncio.run(run())
    assert restart(tmp_path)[0].query()["totals"]["requests"] == 2


def test_rejects_bad_settings_and_other_bucket_sizes(tmp_path):
    with pytest.raises(ValueError):
        LedgerJournal(SpendLedger())
    ledger, journal = make(tmp_path)
    with pytest.raises(ValueError):
        LedgerJournal(ledger, interval_s=0)

    async def run():
        await journal.start()
        ledger.record("a", "m", "miss", usage(1))
        await journal.flush()

    asyncio.run(run())
    with pytest.raises(ValueError):
        restart(tmp_path, bucket_s=60)


DAY = 86_400


class Uptime:
    """A gateway that stays up for days: one request per tenant and hour."""

    def __init__(self, tmp_path):
        self.t = 0.0
        self.ledger = SpendLedger(
            default_price=(1.0, 1.0),
            clock=lambda: self.t,
            path=str(tmp_path / "ledger.json"),
            hourly_days=2,
        )
        self.journal = LedgerJournal(self.ledger, interval_s=3600)

    async def days(self, first, last):
        for hour in range(first * 24, last * 24):
            self.t = hour * 3600.0
            for t in ("a", "b"):
                self.ledger.record(t, "m", "miss", usage(1))
            await self.journal.flush()
            await self.journal.compact()


def reopen(tmp_path):
    up = Uptime(tmp_path)
    up.t = 9 * DAY + 23 * 3600
    asyncio.run(up.journal.start())
    return up


def test_long_uptime_keeps_memory_and_journal_bounded(tmp_path):
    async def run():
        up = Uptime(tmp_path)
        await up.journal.start()
        await up.days(0, 10)  # killed here
        assert up.journal.folds == 7
        assert len(up.ledger.rows) == 2 * (7 + 3 * 24)
        # Only what was booked since the last fold is in the journal.
        assert len((tmp_path / "ledger.json.journal").read_text().splitlines()) == 1 + 2 * 23
        return up.ledger.query(group_by=("tenant", "bucket"))

    before = asyncio.run(run())
    assert reopen(tmp_path).ledger.query(group_by=("tenant", "bucket")) == before


def test_crash_between_folding_and_dropping_the_journal_counts_nothing_twice(tmp_path):
    async def run():
        up = Uptime(tmp_path)
        await up.journal.start()
        await up.days(0, 3)
        up.t = 9 * DAY
        up.ledger.record("a", "m", "miss", usage(1))
        await up.journal.flush()
        up.journal._drop = lambda: None  # killed after the rename, before the unlink
        assert await up.journal.compact() > 0

    asyncio.run(run())
    lines = (tmp_path / "ledger.json.journal").read_text().splitlines()
    assert len(lines) > 100  # hours that the main file now holds as days
    ledger = reopen(tmp_path).ledger
    assert ledger.totals("a")["requests"] == 73 and ledger.totals("b")["requests"] == 72
    assert len(ledger.rows) == 7


def test_failed_fold_loses_nothing(tmp_path, monkeypatch):
    import posteriorcache.gateway.ledger_journal as module

    real = module.write_snapshot

    def main_file_refused(path, *args, **kw):
        if path.endswith("ledger.json"):
            raise OSError(28, "No space left on device")
        return real(path, *args, **kw)

    async def run():
        up = Uptime(tmp_path)
        await up.journal.start()
        await up.days(0, 2)
        with monkeypatch.context() as m:
            m.setattr(module, "write_snapshot", main_file_refused)
            await up.days(2, 6)
        assert up.journal.failures > 0 and up.journal.folds == 0
        return up.ledger.totals("a")

    before = asyncio.run(run())  # killed: only the journal was ever written
    assert not (tmp_path / "ledger.json").exists()
    up = reopen(tmp_path)
    assert up.ledger.totals("a") == before and before["requests"] == 6 * 24
    assert up.ledger.rolled_until == 5 * DAY


def test_spend_booked_while_folding_is_kept(tmp_path, monkeypatch):
    import posteriorcache.gateway.ledger_journal as module

    real = module.write_snapshot

    async def run():
        up = Uptime(tmp_path)
        await up.journal.start()
        await up.days(0, 2)
        up.t = 5 * DAY
        up.ledger.record("a", "m", "miss", usage(1))

        def slow(path, snapshot, **kw):
            lines = iter(snapshot.lines)
            first = next(lines)
            up.ledger.record("a", "m", "miss", usage(1))  # after the capture
            return real(path, module.Snapshot(snapshot.entries, [first, *lines]), **kw)

        monkeypatch.setattr(module, "write_snapshot", slow)
        await up.journal.compact()
        monkeypatch.setattr(module, "write_snapshot", real)
        saved = json.loads((tmp_path / "ledger.json").read_text())["rows"]
        assert sum(r["requests"] for r in saved if r["tenant"] == "a") == 49
        assert await up.journal.flush() == 1

    asyncio.run(run())
    assert reopen(tmp_path).ledger.totals("a")["requests"] == 50


def test_ledger_without_a_file_folds_as_it_books():
    t = 0.0
    ledger = SpendLedger(clock=lambda: t, hourly_days=1)
    for hour in range(240):
        t = hour * 3600.0
        ledger.record("a", "m", "miss", usage(1))
    assert len(ledger.rows) == 8 + 48
    assert ledger.totals("a")["requests"] == 240


def test_cli_hourly_days(tmp_path):
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.__main__ import build_app, parse_args

    argv = ["--usage-ledger", str(tmp_path / "ledger.json")]
    assert build_app(parse_args(argv)).state.ledger.hourly_days == 31
    assert build_app(parse_args([*argv, "--ledger-hourly-days", "0"])).state.ledger.hourly_days is None
    cfg = tmp_path / "g.toml"
    cfg.write_text(f'[gateway]\nusage_ledger = "{tmp_path / "ledger.json"}"\nledger_hourly_days = 7\n')
    app = build_app(parse_args(["--config", str(cfg)]))
    assert app.state.ledger.hourly_days == 7
    with TestClient(app) as client:
        app.state.ledger.record("a", "m", "miss", usage(1))
        assert client.get("/stats").json()["ledger_journal"]["ledger_rows"] == 1
        assert "posteriorcache_ledger_rows 1\n" in client.get("/metrics").text
