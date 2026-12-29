"""What the cascade learned survives a restart, unless it no longer applies."""

import asyncio
import json

import pytest
from cascades import cascade_with_bar
from fastapi.testclient import TestClient
from test_gateway_cascade_patience import SILENT, Server, ask, virtual, warm

from softmaxx.gateway.__main__ import build_app, build_parser
from softmaxx.gateway.backends import OpenAICompatibleBackend
from softmaxx.gateway.cascade import (
    MAX_SAVED_CATEGORIES,
    PATIENCE_SAMPLES,
    CascadeBackend,
)
from softmaxx.gateway.response_cache import ResponseCache
from softmaxx.gateway.snapshot import CacheSnapshotter


def cascade(small=None, **kwargs):
    kwargs.setdefault("small_model", "tiny")
    return cascade_with_bar(small or Server("small", 0.5), Server("large", 2.0), **kwargs)


def taught(**kwargs) -> CascadeBackend:
    c = cascade(**kwargs)
    for i in range(100):
        c.observe("faq", i % 10 > 0)
        c.observe("math", False)
        c._note_wait("reply", "faq", 0.5)
        c._note_wait("commit", "faq", 0.1)
    return c


def acceptance(c) -> dict:
    return c.cascade_stats()["acceptance"]


def patience(c) -> dict:
    return c.cascade_stats()["patience_s"]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "cascade.jsonl"


def test_everything_learned_comes_back(path):
    old = taught()
    assert old.save(path) == 2
    new = cascade()
    assert new.load(path) == 2
    assert acceptance(new) == acceptance(old) == {"faq": 0.8922, "math": 0.0098}
    assert patience(new) == patience(old) == {"reply": {"faq": 1.0}, "commit": {"faq": 0.25}}


def test_a_restarted_cascade_skips_a_hopeless_category_at_once(path):
    taught().save(path)
    new = cascade(cost_ratio=0.3)
    new.load(path)
    assert not any(new.should_try_small("math") for _ in range(200))
    assert all(new.should_try_small("faq") for _ in range(200))


def test_a_server_silent_since_the_restart_is_not_waited_for(path):
    async def go():
        old = cascade(policy="cascade")
        await warm(old)
        old.save(path)
        for restored, seconds in ((True, 3.0), (False, SILENT)):
            new = cascade(Server("small", SILENT), policy="cascade")
            if restored:
                new.load(path)
            _, took = await ask(new)
            assert took == seconds

    virtual(go())


def test_what_was_learned_since_the_start_is_kept_and_counts_as_newer(path):
    taught().save(path)
    new = cascade()
    for _ in range(600):  # more than the window of waits holds
        new.observe("faq", False)
        new._note_wait("reply", "faq", 3.0)
    new.load(path)
    assert acceptance(new)["faq"] == round(91 / 702, 4)
    assert patience(new)["reply"] == {"faq": 6.0}


def test_the_prior_is_not_saved_as_evidence(path):
    taught().save(path)
    new = cascade(prior=(3.0, 1.0))
    new.load(path)
    assert acceptance(new)["faq"] == round(93 / 104, 4)
    # Nor does it pile up over many restarts.
    for _ in range(5):
        new.save(path)
        new = cascade(prior=(3.0, 1.0))
        new.load(path)
    assert acceptance(new)["faq"] == round(93 / 104, 4)


def test_weight_discounts_the_verdicts(path):
    taught().save(path)
    new = cascade()
    new.load(path, weight=0.1)
    assert acceptance(new) == {"faq": round(10 / 12, 4), "math": round(1 / 12, 4)}
    assert patience(new)["reply"] == {"faq": 1.0}

    fresh = cascade()
    assert fresh.load(path, weight=0) == 0
    assert acceptance(fresh) == {} and patience(fresh) == {}
    with pytest.raises(ValueError):
        fresh.load(path, weight=1.5)


def test_another_small_model_starts_afresh(path):
    taught().save(path)
    new = cascade(small_model="tiny-v2")
    assert new.load(path) == 0
    assert acceptance(new) == {} and patience(new) == {}


def test_an_unnamed_small_model_is_known_by_its_address(path):
    at = OpenAICompatibleBackend
    taught(small=at("http://user:secret@a/v1"), small_model=None).save(path)
    assert "http://a/v1" in path.read_text() and "secret" not in path.read_text()
    assert cascade(at("http://a/v1/"), small_model=None).load(path) == 2
    assert cascade(at("http://b/v1"), small_model=None).load(path) == 0


@pytest.mark.parametrize(
    "change", [{"min_logprob": -0.2}, {"check_formats": False}, {"policy": "small"}]
)
def test_another_bar_keeps_the_waits_but_not_the_verdicts(path, change):
    taught().save(path)
    new = cascade(**change)
    new.load(path)
    assert acceptance(new) == {}
    assert new._waits_of("reply", "faq").delay() == 0.5


def test_another_commit_point_drops_only_the_waits_for_it(path):
    taught().save(path)
    new = cascade(stream_commit_tokens=8)
    new.load(path)
    assert patience(new) == {"reply": {"faq": 1.0}}
    assert "faq" in acceptance(new)


def test_a_paused_server_gets_a_new_chance_after_a_restart(path):
    old = taught(fail_threshold=1)
    old._small_fault()
    assert not old.small_healthy
    old.save(path)
    new = cascade(fail_threshold=1)
    new.load(path)
    assert new.small_healthy


def test_the_file_keeps_only_the_busiest_categories(path):
    c = taught()
    for i in range(MAX_SAVED_CATEGORIES + 50):
        c.observe(f"made-up-{i}", True)
        c._note_wait("reply", f"made-up-{i}", 0.5)
    assert c.save(path) == MAX_SAVED_CATEGORIES
    new = cascade()
    assert new.load(path) == MAX_SAVED_CATEGORIES
    assert {"faq", "math"} <= set(acceptance(new))
    # Unknown categories are still judged by all of them together.
    assert new._patience_s("reply", "never seen") == 1.0


def test_a_missing_file_is_a_first_start(path):
    assert cascade().load(path) == 0


@pytest.mark.parametrize(
    "bad",
    [
        '{"category": "faq", "accepted": NaN, "rejected": 1}',
        '{"category": "faq", "accepted": -3, "rejected": 1}',
        '{"category": "faq", "wait_for": "reply", "seconds": [Infinity]}',
        '{"category": "faq", "acc',
    ],
)
def test_a_damaged_file_changes_nothing(path, bad):
    taught().save(path)
    path.write_text(path.read_text() + bad + "\n")
    new = cascade()
    with pytest.raises(ValueError):
        new.load(path)
    assert acceptance(new) == {} and patience(new) == {}


def test_other_snapshots_are_refused(path):
    path.write_text(json.dumps({"version": 1, "kind": "semantic"}) + "\n")
    with pytest.raises(ValueError):
        cascade().load(path)


def test_too_few_waits_are_added_to_after_the_restart(path):
    async def go():
        old = cascade(policy="cascade")
        await warm(old, n=PATIENCE_SAMPLES - 5)
        old.save(path)
        new = cascade(policy="cascade")
        new.load(path)
        assert patience(new) == {}
        await warm(new, n=5)
        assert patience(new) == {"reply": {"default": 1.0}}

    virtual(go())


# -- through the gateway ------------------------------------------------


def gateway(path, *flags):
    argv = ["--cascade-small", "mock", "--cascade-min-logprob", "-1", "--cascade-small-model", "tiny", "--mock-small-quality", "0"]
    argv += ["--mock-time-scale", "0", "--cache-snapshot", str(path), *flags]
    return TestClient(build_app(build_parser().parse_args(argv)))


def fail_math(client, n=30):
    """The mock small model is never good enough here."""
    for i in range(n):
        body = {"model": "auto", "messages": [{"role": "user", "content": f"sum {i}"}]}
        r = client.post(
            "/v1/chat/completions", json=body, headers={"X-Softmaxx-Category": "math"}
        )
        assert r.status_code == 200


def test_the_gateway_saves_and_restores_it_with_the_caches(tmp_path):
    path = tmp_path / "cache.jsonl"
    with gateway(path) as client:
        fail_math(client)
        learned = client.get("/stats").json()["cascade"]["acceptance"]
    assert learned["math"] < 0.2
    with gateway(path) as client:
        stats = client.get("/stats").json()
        metrics = client.get("/metrics").text
    assert stats["cascade"]["acceptance"] == learned
    assert stats["snapshot"]["cascade_restored"] == 1
    assert stats["snapshot"]["cascade_path"] == f"{path}.cascade"
    assert "softmaxx_snapshot_restored_cascade 1" in metrics

    with gateway(path, "--cascade-restore-weight", "0") as client:
        assert client.get("/stats").json()["cascade"]["acceptance"] == {}


@pytest.mark.parametrize("bad", ["not json\n", "[]\n", '{"version": 1, "kind": "cascade"}\n{}\n'])
def test_the_gateway_starts_with_a_damaged_file(tmp_path, bad):
    path = tmp_path / "cache.jsonl"
    (tmp_path / "cache.jsonl.cascade").write_text(bad)
    with gateway(path) as client:
        fail_math(client, 1)
        assert client.get("/stats").json()["snapshot"]["failures"] == 1


def test_no_cascade_no_file(tmp_path):
    path = tmp_path / "cache.jsonl"
    app = build_app(build_parser().parse_args(["--cache-snapshot", str(path)]))
    with TestClient(app) as client:
        assert "cascade_path" not in client.get("/stats").json()["snapshot"]
    assert not (tmp_path / "cache.jsonl.cascade").exists()


def test_periodic_saves_include_it(tmp_path):
    cache = ResponseCache()
    snap = CacheSnapshotter(cache, tmp_path / "c")
    snap.attach_cascade(taught())
    asyncio.run(snap.save_async())
    assert snap.last_saved_cascade == 2
    assert cascade().load(tmp_path / "c.cascade") == 2


def test_a_weight_outside_0_to_1_stops_the_start(tmp_path):
    with pytest.raises(ValueError, match="restore weight"):
        gateway(tmp_path / "c", "--cascade-restore-weight", "2")


def timed(**kwargs) -> CascadeBackend:
    """A small model that takes 8 s, known to be too slow beside a large one."""
    c = taught(**kwargs)
    for _ in range(100):
        c._note_wait("reply", "faq", 8.0)
        for wait_for, seconds in (("reply", 2.0), ("commit", 0.01)):
            c._note_large(wait_for, "faq", seconds)
    return c


def test_the_limit_on_a_slow_small_model_survives_a_restart(path):
    timed().save(path)
    new = cascade()
    new.load(path)
    assert patience(new) == patience(timed()) == {"reply": {"faq": 6.0}, "commit": {"faq": 0.25}}


@pytest.mark.parametrize(
    "change, limits",
    [
        ({"large_model": "another"}, (None, None)),
        ({"small_model": "another"}, (None, None)),
        ({"stream_commit_tokens": 8}, (6.0, None)),
    ],
)
def test_the_large_models_times_are_only_used_for_what_was_timed(path, change, limits):
    timed().save(path)
    new = cascade(**change)
    new.load(path)
    assert tuple(new._slowest_allowed(w, "faq") for w in ("reply", "commit")) == limits


def test_a_file_from_before_the_limit_still_loads(path):
    timed().save(path)
    header, *rest = path.read_text().splitlines()
    old = {k: v for k, v in json.loads(header).items() if k != "large"}
    path.write_text("\n".join([json.dumps(old), *rest]) + "\n")
    new = cascade()
    assert new.load(path) == 2
    assert new._slowest_allowed("reply", "faq") is None


def test_damaged_large_model_times_change_nothing(path):
    timed().save(path)
    path.write_text(path.read_text().replace("2.0,", "-2.0,", 1))
    new = cascade()
    with pytest.raises(ValueError):
        new.load(path)
    assert acceptance(new) == {} and not new._large_waits


def test_max_slowdown_flag(tmp_path):
    with gateway(tmp_path / "c", "--cascade-max-slowdown", "1.5") as client:
        assert client.get("/stats").json()["cascade"]["max_slowdown"] == 1.5


def test_the_large_model_is_not_timed_again_after_a_restart(path):
    old = taught()
    for _ in range(PATIENCE_SAMPLES):
        old._note_large("reply", "faq", 2.0)
    old.save(path)
    new = cascade(time_large=1)
    new.load(path)
    new._maybe_time_large("reply", "faq", None)  # would start a call if a time were missing
    assert new.counts["large_timed"] == 0


def aging(at: float, refresh_large_s: float = 1000.0) -> CascadeBackend:
    return cascade(clock=lambda: at, refresh_large_s=refresh_large_s)


def test_the_large_models_times_keep_their_age(path):
    old = aging(5000.0)
    old.observe("faq", True)
    for _ in range(100):
        old._large_waits_of("reply", "faq").observe(9.0, now=3000.0)
    for _ in range(PATIENCE_SAMPLES):
        old._large_waits_of("reply", "faq").observe(2.0, now=4960.0)
    old.save(path)
    new = aging(7.0)  # another clock; the time in between is not counted
    new.load(path)
    times = new._large_waits["reply", "faq"]
    assert times.usual(now=7.0) == 2.0
    assert not times.due(now=16.0) and times.due(now=17.0)  # 50 s after the last one


def test_a_file_without_ages_still_loads(path):
    timed().save(path)
    header, *rest = path.read_text().splitlines()
    old = json.loads(header)
    for row in old["large"]["waits"]:
        del row["ages"]
    path.write_text("\n".join([json.dumps(old), *rest]) + "\n")
    new = cascade()
    new.load(path)
    assert new._slowest_allowed("reply", "faq") == 6.0


def test_ages_that_do_not_match_the_times_change_nothing(path):
    timed().save(path)
    header, *rest = path.read_text().splitlines()
    bad = json.loads(header)
    bad["large"]["waits"][0]["ages"].pop()
    path.write_text("\n".join([json.dumps(bad), *rest]) + "\n")
    new = cascade()
    with pytest.raises(ValueError):
        new.load(path)
    assert acceptance(new) == {} and not new._large_waits
