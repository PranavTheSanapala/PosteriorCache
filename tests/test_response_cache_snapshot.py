import json

import pytest

from posteriorcache.gateway.response_cache import ResponseCache


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def reply(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def test_snapshot_round_trip_keeps_entries_owners_order_and_age(tmp_path):
    clock = FakeClock()
    cache = ResponseCache(ttl_s=100, clock=clock)
    cache.put("a", reply("A"), owner="t1")
    clock.t = 30
    cache.put("b", reply("B"), owner="t2")
    path = tmp_path / "cache.jsonl"
    assert cache.save(path) == 2

    # A new process: different clock origin, same ages.
    clock2 = FakeClock(5000.0)
    warm = ResponseCache(ttl_s=100, clock=clock2)
    assert warm.load(path) == 2
    assert warm.get("a") == reply("A")
    assert warm.owner_entries() == {"t1": 1, "t2": 1}
    clock2.t += 75  # "a" was 30 s old at save -> now 105 s, expired; "b" is 75 s old
    assert warm.get("b") == reply("B")
    assert warm.get("a") is None


def test_lru_order_survives_restore(tmp_path):
    cache = ResponseCache(max_entries=3, clock=FakeClock())
    for k in "abc":
        cache.put(k, reply(k))
    cache.get("a")  # LRU order now b, c, a
    path = tmp_path / "c.jsonl"
    cache.save(path)
    warm = ResponseCache(max_entries=3, clock=FakeClock())
    warm.load(path)
    warm.put("d", reply("d"))
    assert warm.get("b") is None  # b was least recently used
    assert warm.get("a") is not None


def test_expired_entries_are_not_saved_and_capacity_is_enforced(tmp_path):
    clock = FakeClock()
    cache = ResponseCache(ttl_s=10, clock=clock)
    cache.put("old", reply("old"))
    clock.t = 20
    cache.put("new1", reply("1"))
    cache.put("new2", reply("2"))
    path = tmp_path / "c.jsonl"
    assert cache.save(path) == 2

    small = ResponseCache(max_entries=1, ttl_s=10, clock=FakeClock())
    assert small.load(path) == 2
    assert len(small) == 1 and small.get("new2") is not None


def test_learned_priors_are_restored_so_admission_starts_warm(tmp_path):
    clock = FakeClock()
    cache = ResponseCache(admission_threshold=0.5, horizon=60, clock=clock)
    for i in range(20):  # "faq" keys repeat within the horizon
        clock.t += 1
        cache.get(f"faq{i % 2}", "faq")
    learned = cache.model.categories["faq"].mean
    assert learned > 0.5
    path = tmp_path / "c.jsonl"
    cache.save(path)

    warm = ResponseCache(admission_threshold=0.5, horizon=60, clock=FakeClock())
    warm.load(path)
    assert warm.model.categories["faq"].mean == pytest.approx(learned)
    assert warm.put("new-faq", reply("x"), "faq")  # admitted on the restored prior
    cold = ResponseCache(admission_threshold=0.6, clock=FakeClock())
    assert not cold.put("new-faq", reply("x"), "faq")


def test_missing_file_loads_nothing_and_bad_version_raises(tmp_path):
    cache = ResponseCache()
    assert cache.load(tmp_path / "absent.jsonl") == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"version": 99}) + "\n")
    with pytest.raises(ValueError):
        cache.load(bad)


def test_save_is_atomic_no_tmp_left_behind(tmp_path):
    cache = ResponseCache(clock=FakeClock())
    cache.put("a", reply("A"))
    path = tmp_path / "c.jsonl"
    cache.save(path)
    assert [p.name for p in tmp_path.iterdir()] == ["c.jsonl"]
