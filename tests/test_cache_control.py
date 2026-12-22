import json

import pytest

from posteriorcache.gateway.cache_control import DEFAULT, CacheDirectives, parse_cache_control
from posteriorcache.gateway.response_cache import ResponseCache


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def resp(text="a"):
    return {"choices": [{"message": {"content": text}}], "usage": {"total_tokens": 3}}


@pytest.mark.parametrize(
    "headers, expected",
    [
        ({}, DEFAULT),
        ({"cache-control": "no-cache"}, CacheDirectives(no_cache=True)),
        ({"cache-control": "No-Store"}, CacheDirectives(no_store=True)),
        ({"cache-control": "max-age=30"}, CacheDirectives(max_age=30.0)),
        ({"cache-control": "max-age=60, max-age=10"}, CacheDirectives(max_age=10.0)),
        ({"cache-control": "max-age=0"}, CacheDirectives(no_cache=True, max_age=0.0)),
        ({"cache-control": "max-age=soon, private"}, DEFAULT),
        ({"pragma": "no-cache"}, CacheDirectives(no_cache=True)),
        ({"x-posteriorcache-ttl": "120"}, CacheDirectives(ttl=120.0)),
        ({"x-posteriorcache-ttl": "-5"}, DEFAULT),
        (
            {"cache-control": "no-cache, no-store", "x-posteriorcache-ttl": "5"},
            CacheDirectives(no_cache=True, no_store=True, ttl=5.0),
        ),
    ],
)
def test_parse(headers, expected):
    assert parse_cache_control(headers) == expected


def test_lookup_flags():
    assert DEFAULT.lookup and DEFAULT.semantic_lookup
    assert not CacheDirectives(no_cache=True).lookup
    fresh = CacheDirectives(max_age=5)
    assert fresh.lookup and not fresh.semantic_lookup


def test_max_age_misses_without_evicting():
    clock = Clock()
    cache = ResponseCache(clock=clock)
    cache.put("k", resp())
    clock.t = 40
    assert cache.lookup("k", max_age=30) is None
    assert cache.stats()["stale"] == 1
    hit = cache.lookup("k", max_age=60)
    assert hit is not None and hit[1] == pytest.approx(40)
    assert cache.get("k") == resp()


def test_per_entry_ttl_is_capped_by_cache_ttl():
    clock = Clock()
    cache = ResponseCache(ttl_s=100, clock=clock)
    cache.put("short", resp(), ttl=10)
    cache.put("long", resp(), ttl=10_000)
    clock.t = 11
    assert cache.get("short") is None
    assert cache.get("long") is not None
    clock.t = 101
    assert cache.get("long") is None


def test_snapshot_keeps_per_entry_ttl(tmp_path):
    clock = Clock()
    cache = ResponseCache(ttl_s=100, clock=clock)
    cache.put("short", resp(), ttl=10)
    cache.put("plain", resp())
    path = tmp_path / "snap.jsonl"
    clock.t = 5
    assert cache.save(path) == 2
    lines = [json.loads(line) for line in path.read_text().splitlines()[1:]]
    assert {line["key"]: line.get("ttl") for line in lines} == {"short": 10, "plain": None}

    clock2 = Clock()
    restored = ResponseCache(ttl_s=100, clock=clock2)
    assert restored.load(path) == 2
    clock2.t = 6  # 11 s old now
    assert restored.get("short") is None
    assert restored.get("plain") is not None


def _freshness_bench():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "benchmarks" / "cache_freshness.py"
    spec = importlib.util.spec_from_file_location("cache_freshness", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_freshness_benchmark_max_age_beats_one_global_ttl():
    mod = _freshness_bench()
    reqs = [r for r in mod.workload(seed=1) if r[0] < 600]
    long_ttl = mod.run(reqs, 3600.0, directives=False)
    short_ttl = mod.run(reqs, 30.0, directives=False)
    per_request = mod.run(reqs, 3600.0, directives=True)
    assert long_ttl["violations"] > 0
    assert per_request["violations"] == short_ttl["violations"] == 0
    assert per_request["hit_rate"] > short_ttl["hit_rate"]
