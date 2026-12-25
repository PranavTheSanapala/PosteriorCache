from itertools import pairwise

import pytest

from posteriorcache.gateway.ledger import SpendCapExceeded, SpendLedger


class Clock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def usage(prompt: int, completion: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def test_prices_per_model_with_prefix_match_and_default():
    ledger = SpendLedger(prices={"gpt-4o": (2.5, 10.0), "gpt-4o-mini": (0.15, 0.6)}, default_price=(1.0, 1.0))
    assert ledger.price_of("gpt-4o-2024-08-06") == (2.5, 10.0)
    assert ledger.price_of("gpt-4o-mini-2024-07-18") == (0.15, 0.6)  # longest prefix wins
    assert ledger.price_of("llama") == (1.0, 1.0)
    assert ledger.cost("gpt-4o", 1_000_000, 100_000) == pytest.approx(3.5)


def test_backend_answers_bill_and_cache_answers_save():
    ledger = SpendLedger(prices={"m": (1.0, 4.0)}, clock=Clock(10))
    miss = ledger.record("acme", "m", "miss", usage(1000, 500))
    hit = ledger.record("acme", "m", "hit", usage(1000, 500))
    assert miss.billed_dollars == pytest.approx(0.003)
    assert (hit.billed_dollars, hit.saved_dollars, hit.saved_tokens) == (0.0, pytest.approx(0.003), 1500)
    totals = ledger.query(tenant="acme")["totals"]
    assert totals["requests"] == 2
    assert totals["billed_input_tokens"] == 1000 and totals["billed_output_tokens"] == 500
    assert totals["outcomes"] == {"hit": 1, "miss": 1}


def test_query_groups_and_filters_by_time_bucket():
    clock = Clock(0)
    ledger = SpendLedger(default_price=(1.0, 1.0), bucket_s=60, cap_window_s=600, clock=clock)
    ledger.record("a", "m1", "miss", usage(100, 0))
    clock.t = 61
    ledger.record("a", "m2", "miss", usage(200, 0))
    ledger.record("b", "m1", "miss", usage(300, 0))
    by_bucket = ledger.query(group_by=("bucket",))["data"]
    assert [(r["bucket_start"], r["bucket_end"], r["requests"]) for r in by_bucket] == [(0, 60, 1), (60, 120, 2)]
    by_tenant_model = ledger.query(group_by=("tenant", "model"))["data"]
    assert [(r["tenant"], r["model"]) for r in by_tenant_model] == [("a", "m1"), ("a", "m2"), ("b", "m1")]
    recent = ledger.query(start=60, group_by=())
    assert recent["data"][0]["billed_input_tokens"] == 500
    with pytest.raises(ValueError):
        ledger.query(group_by=("day",))


def test_cap_refuses_until_window_resets_and_cache_answers_do_not_count():
    clock = Clock(100)
    ledger = SpendLedger(default_price=(10.0, 10.0), bucket_s=100, cap_window_s=1000, default_cap=0.01,
                         caps={"vip": 1.0}, clock=clock)
    ledger.record("a", "m", "hit", usage(10_000, 0))  # $0.10 saved, nothing billed
    ledger.check_cap("a")
    ledger.record("a", "m", "miss", usage(1000, 0))  # exactly the $0.01 cap
    with pytest.raises(SpendCapExceeded) as exc:
        ledger.check_cap("a")
    assert exc.value.retry_after == pytest.approx(900)
    assert ledger.budget("a")["remaining_dollars"] == 0
    ledger.record("vip", "m", "miss", usage(1000, 0))
    ledger.check_cap("vip")  # per-tenant override
    clock.t = 1000  # next window
    ledger.check_cap("a")
    assert ledger.spent("a") == 0
    assert ledger.refused == 1


def test_bucket_must_divide_window():
    with pytest.raises(ValueError):
        SpendLedger(bucket_s=7, cap_window_s=100)


def test_save_and_load_round_trip(tmp_path):
    path = str(tmp_path / "ledger.json")
    ledger = SpendLedger(default_price=(1.0, 2.0), clock=Clock(5), path=path)
    ledger.record("a", "m", "miss", usage(100, 50))
    ledger.record("a", "m", "semantic", usage(100, 50))
    assert ledger.save() == 1
    again = SpendLedger(default_price=(1.0, 2.0), clock=Clock(5), path=path)
    assert again.load() == 1
    assert again.query()["totals"] == ledger.query()["totals"]
    assert SpendLedger(path=str(tmp_path / "absent.json")).load() == 0
    with pytest.raises(ValueError):
        SpendLedger(bucket_s=60, cap_window_s=600).load(path)


def test_quote_prices_a_request_without_booking_it():
    ledger = SpendLedger(prices={"m": (1.0, 4.0)}, default_cap=0.01, clock=Clock(10))
    q = ledger.quote("acme", "m", 1000, 500)
    assert q["billed_dollars"] == {"min": pytest.approx(0.001), "max": pytest.approx(0.003)}
    assert q["saved_dollars"] == {"min": 0.0, "max": 0.0}
    assert q["refused"] is False and q["may_exceed_cap"] is False
    assert q["budget"]["remaining_dollars"] == pytest.approx(0.01)
    assert ledger.rows == {}  # a quote books nothing

    hit = ledger.quote("acme", "m", 1000, 500, cached=True)
    assert hit["billed_dollars"] == {"min": 0.0, "max": 0.0}
    assert hit["saved_dollars"]["max"] == pytest.approx(0.003)
    unbounded = ledger.quote("acme", "m", 1000, None)
    assert unbounded["billed_dollars"]["max"] is None and unbounded["may_exceed_cap"] is None


def test_quote_flags_cap_overrun_and_refusal():
    ledger = SpendLedger(prices={"m": (1.0, 4.0)}, default_cap=0.005, clock=Clock(10))
    ledger.record("acme", "m", "miss", usage(1000, 500))  # $0.003 spent
    assert ledger.quote("acme", "m", 1000, 500)["may_exceed_cap"] is True  # could reach $0.006
    assert ledger.quote("acme", "m", 1000, 100)["may_exceed_cap"] is False
    assert ledger.quote("acme", "m", 1000, 500, cached=True)["may_exceed_cap"] is False
    ledger.record("acme", "m", "miss", usage(1000, 500))  # $0.006 >= cap
    q = ledger.quote("acme", "m", 10, 10)
    assert q["refused"] is True and q["budget"]["remaining_dollars"] == 0
    assert ledger.quote("acme", "m", 10, 10, cached=True)["refused"] is False  # hits stay free
    assert ledger.quote("other", "m", 10, 10)["refused"] is False


def test_running_window_spend_matches_a_full_recount(tmp_path):
    clock = Clock(0)
    path = str(tmp_path / "ledger.json")
    ledger = SpendLedger(default_price=(1.0, 2.0), bucket_s=100, cap_window_s=1000, clock=clock, path=path)

    def recount(tenant):
        start, _ = ledger.window()
        return sum(r.billed_dollars for (t, _, b), r in ledger.rows.items() if t == tenant and b >= start)

    for i in range(60):
        clock.t = i * 55  # crosses three windows
        ledger.record(f"t{i % 3}", f"m{i % 2}", "hit" if i % 5 == 0 else "miss", usage(1000 + i, 10))
        for t in ("t0", "t1", "t2", "absent"):
            assert ledger.spent(t) == pytest.approx(recount(t))
    clock.t = 1500  # the clock steps back into an earlier window
    assert ledger.spent("t1") == pytest.approx(recount("t1"))
    ledger.save()
    before = ledger.spent("t1")
    ledger.load()  # merges on top, so the window's spend doubles
    assert ledger.spent("t1") == pytest.approx(2 * before) == pytest.approx(recount("t1"))


def test_cap_check_does_not_scan_history():
    class CountingRows(dict):
        scans = 0

        def items(self):
            CountingRows.scans += 1
            return super().items()

    ledger = SpendLedger(default_price=(1.0, 1.0), default_cap=100.0, clock=Clock(10))
    ledger.rows = CountingRows()
    for _ in range(50):
        ledger.check_cap("t")
        ledger.record("t", "m", "miss", usage(10, 10))
    assert CountingRows.scans == 1


def test_running_totals_match_a_query_over_all_rows(tmp_path):
    clock = Clock(0)
    ledger = SpendLedger(default_price=(1.0, 2.0), clock=clock, path=str(tmp_path / "ledger.json"))
    for i in range(40):
        clock.t = i * 5000
        ledger.record(f"t{i % 3}", f"m{i % 2}", "hit" if i % 4 == 0 else "miss", usage(1000 + i, 10))
    ledger.save()

    def check(tenant):
        want = ledger.query(tenant=tenant, group_by=())["totals"]
        got = ledger.totals(tenant)
        for name in ("billed_dollars", "saved_dollars"):
            assert got.pop(name) == pytest.approx(want.pop(name))
        assert got == want

    for t in ("t0", "t1", "t2", "absent"):
        check(t)
    ledger.load()  # merges on top
    check("t1")
    ledger.record("new", "m", "miss", usage(5, 5))
    check("new")
    assert ledger.tenants() == ["new", "t0", "t1", "t2"]


def test_stats_and_metrics_do_not_scan_history():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app
    from posteriorcache.gateway.backends import MockBackend

    ledger = SpendLedger(default_price=(1.0, 1.0), clock=Clock(10))
    ledger.record("a", "m", "miss", usage(1_000_000, 0))
    ledger.budget("a")  # counts the window once

    class NoScan(dict):
        def items(self):
            raise AssertionError("scanned the ledger's history")

        __iter__ = keys = values = items

    ledger.rows = NoScan(ledger.rows)
    client = TestClient(create_app(MockBackend(time_scale=0), ledger=ledger))
    assert client.get("/stats").json()["ledger"]["a"]["billed_dollars"] == 1.0
    assert 'posteriorcache_tenant_dollars_total{tenant="a",kind="billed"} 1.0' in client.get("/metrics").text


DAY = 86_400


def daily_sums(ledger):
    sums: dict = {}
    for d in ledger.query(group_by=("tenant", "model", "bucket"))["data"]:
        key = d["tenant"], d["model"], d["bucket_start"] // DAY
        n, dollars = sums.get(key, (0, 0.0))
        sums[key] = n + d["requests"], dollars + d["billed_dollars"]
    return {k: (n, pytest.approx(dollars)) for k, (n, dollars) in sums.items()}


def ten_days(clock, **kw):
    ledger = SpendLedger(default_price=(1.0, 2.0), clock=clock, **kw)
    for hour in range(10 * 24):
        clock.t = hour * 3600 + 5
        for t in ("a", "b"):
            ledger.record(t, "m", "hit" if hour % 3 == 0 else "miss", usage(1000 + hour, 10))
    return ledger


def test_compact_folds_old_hours_into_days_and_keeps_every_sum(tmp_path):
    clock = Clock(0)
    ledger = ten_days(clock, hourly_days=3, path=str(tmp_path / "ledger.json"))
    sums, totals, spent = daily_sums(ledger), ledger.query(), ledger.spent("a")
    removed = ledger.compact()
    # Days 0 to 5 are more than three days old at the end of day 9.
    assert removed == 2 * 6 * 23 and len(ledger.rows) == 2 * (6 + 4 * 24)
    assert daily_sums(ledger) == sums
    after = ledger.query()
    assert after["totals"]["requests"] == totals["totals"]["requests"]
    assert after["totals"]["billed_dollars"] == pytest.approx(totals["totals"]["billed_dollars"])
    assert ledger.spent("a") == spent
    data = ledger.query(tenant="a", group_by=("bucket",))["data"]
    widths = [d["bucket_end"] - d["bucket_start"] for d in data]
    assert widths == [DAY] * 6 + [3600] * 96
    assert all(a["bucket_end"] == b["bucket_start"] for a, b in pairwise(data))
    assert ledger.compact() == 0  # until the next day
    clock.t += DAY
    assert ledger.compact() == 2 * 23

    # A restart remembers which rows are days, even with folding switched off.
    ledger.save()
    again = SpendLedger(default_price=(1.0, 2.0), clock=clock, path=ledger.path)
    again.load()
    assert again.query(group_by=("tenant", "bucket")) == ledger.query(group_by=("tenant", "bucket"))
    assert daily_sums(again) == sums


def test_loading_hourly_rows_over_folded_days_folds_them_too(tmp_path):
    clock = Clock(0)
    path = str(tmp_path / "ledger.json")
    ten_days(clock, path=path).save()
    folded = ten_days(clock, hourly_days=3)
    folded.compact()
    size = len(folded.rows)
    folded.load(path)
    assert len(folded.rows) == size
    assert folded.query()["totals"]["requests"] == 2 * 480


def test_compact_never_touches_the_current_cap_window():
    clock = Clock(0)
    ledger = ten_days(clock, hourly_days=1, cap_window_s=7 * DAY)
    spent = ledger.spent("a")
    ledger.compact()
    assert ledger.rolled_until == 7 * DAY
    ledger._window_start = None  # recount from the rows
    assert ledger.spent("a") == pytest.approx(spent)


def test_clock_jumps_cannot_split_or_close_days():
    clock = Clock(0)
    ledger = ten_days(clock, hourly_days=3)
    clock.t += 1000 * DAY  # a bad clock: the last day with spend stays open
    ledger.compact()
    assert ledger.rolled_until == 9 * DAY
    clock.t = 9 * DAY + 7200
    ledger.record("a", "m", "miss", usage(1, 1))
    assert max(b for _, _, b in ledger.rows) == 9 * DAY + 23 * 3600
    clock.t = 2 * DAY + 7200  # and one that steps back into a folded day
    ledger.record("late", "m", "miss", usage(1, 1))
    assert [b for t, _, b in ledger.rows if t == "late"] == [9 * DAY]


def test_hourly_days_must_make_sense():
    for bad in ({"hourly_days": 0}, {"hourly_days": 1, "bucket_s": 7000, "cap_window_s": 7000}):
        with pytest.raises(ValueError):
            SpendLedger(**bad)
