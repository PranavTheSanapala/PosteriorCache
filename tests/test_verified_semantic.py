import random

import pytest

from posteriorcache.gateway.semantic import SemanticCache
from posteriorcache.gateway.verified import VerifiedThreshold, text_equivalent


def body(text):
    return {"model": "m", "messages": [{"role": "user", "content": text}]}


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def test_text_judge():
    judge = text_equivalent(0.8)
    assert judge(answer("Paris is the capital."), answer("paris is the capital"))
    assert not judge(answer("3.1 miles"), answer("8.0 km"))
    assert judge(answer(""), answer(""))


def test_unseen_bin_is_never_served():
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    assert v.decide("faq", 0.99) == "verify"
    assert not v.confident("faq", 0.99)


def test_bin_learns_to_serve_and_stays_per_category():
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    a = answer("yes")
    for _ in range(60):
        v.observe("faq", 0.93, a, a)
    assert v.decide("faq", 0.93) == "serve"
    assert v.decide("units", 0.93) == "verify"  # other category untouched
    assert v.decide("faq", 0.80) == "verify"  # other bin untouched
    assert v.thresholds()["faq"] == pytest.approx(0.92)


def test_errors_keep_a_bin_closed():
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    for i in range(200):
        fresh = answer("no") if i % 10 == 0 else answer("yes")  # 10% wrong
        v.observe("units", 0.95, answer("yes"), fresh)
    assert not v.confident("units", 0.95)
    assert v.labels == {"correct": 180, "wrong": 20}


def test_audit_rate_spot_checks_confident_bins():
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.5, rng=random.Random(1))
    for _ in range(100):
        v.observe("faq", 0.95, answer("a"), answer("a"))
    decisions = [v.decide("faq", 0.95) for _ in range(200)]
    assert 60 < decisions.count("audit") < 140


def test_bad_args():
    with pytest.raises(ValueError):
        VerifiedThreshold(max_error=0)
    with pytest.raises(ValueError):
        VerifiedThreshold(min_sim=1.0)


def test_semantic_cache_labels_candidates_from_fresh_answers():
    v = VerifiedThreshold(max_error=0.1, min_sim=0.6, audit_rate=0.0)
    cache = SemanticCache(verifier=v)
    cache.put(body("How do I reset my password?"), answer("Use the reset link."))
    q = body("how do i reset my password please")
    assert cache.get(q, category="faq") is None  # unsure: treated as a miss
    assert v.decisions["verify"] == 1
    cache.put(q, answer("Use the reset link."))  # backend answer labels it
    assert v.labels["correct"] == 1
    # keep asking paraphrases: once their bin has evidence they are served
    assert not cache._pending
    served = 0
    for i in range(80):
        p = body(f"how do i reset my password please {i % 10}")
        hit = cache.get(p, category="faq")
        if hit is None:
            cache.put(p, answer("Use the reset link."))
        else:
            served += 1
            assert hit[0] == answer("Use the reset link.")
    assert served > 20 and v.decisions["serve"] == served


def test_pending_is_bounded():
    v = VerifiedThreshold(min_sim=0.0, audit_rate=0.0)
    cache = SemanticCache(verifier=v, max_pending=3)
    cache.put(body("hello world"), answer("hi"))
    for i in range(10):
        cache.get(body(f"hello world {i}"))
    assert len(cache._pending) == 3


def test_gateway_learns_to_serve_safe_paraphrases():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.app import create_app
    from posteriorcache.gateway.backends import MockBackend

    class IntentBackend(MockBackend):
        def _response(self, body, prompt, n_prompt, n_out):
            r = super()._response(body, prompt, n_prompt, n_out)
            text = "Use the reset link." if "password" in prompt else "Unknown."
            r["choices"][0]["message"]["content"] = text
            return r

    backend = IntentBackend(time_scale=0)
    v = VerifiedThreshold(max_error=0.2, min_sim=0.6, bin_width=0.1, audit_rate=0.0)
    client = TestClient(create_app(backend, semantic=SemanticCache(verifier=v)))
    headers = {"x-posteriorcache-category": "faq"}
    outcomes = []
    for i in range(60):
        msg = {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": f"reset my password now {i % 12}"}]}
        msg["messages"][0]["content"] += " please" * (i // 12)  # new wording each lap
        r = client.post("/v1/chat/completions", json=msg, headers=headers)
        outcomes.append(r.headers["x-posteriorcache"])
    assert outcomes[0] == "miss" and "semantic" in outcomes[30:]
    stats = client.get("/stats").json()["semantic"]["verifier"]
    assert stats["labels"]["wrong"] == 0 and stats["decisions"]["serve"] == outcomes.count("semantic")
    text = client.get("/metrics").text
    assert 'posteriorcache_semantic_decisions_total{decision="serve"}' in text
    assert 'posteriorcache_semantic_threshold{category="faq"}' in text


def test_gateway_cli_verified_flags():
    from posteriorcache.gateway.__main__ import build_app, build_parser

    args = ["--semantic-max-error", "0.03", "--semantic-min-sim", "0.8", "--semantic-audit", "0.1"]
    sem = build_app(build_parser().parse_args(args)).state.semantic
    assert sem.verifier.max_error == 0.03 and sem.verifier.min_sim == 0.8
    assert sem.verifier.audit_rate == 0.1


def test_lower_bin_borrows_labels_from_bins_above():
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0, min_bin_labels=5)
    a = answer("same")
    for _ in range(100):
        v.observe("faq", 0.97, a, a)
    assert not v.confident("faq", 0.85)  # no labels of its own yet
    for _ in range(5):
        v.observe("faq", 0.85, a, a)
    assert v.confident("faq", 0.85)  # 5 own labels + 100 pooled from above
    assert not v.confident("faq", 0.97 - 0.5)  # below min_sim bins stay closed


def test_bad_bin_is_not_carried_by_good_bins_above():
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    for _ in range(200):
        v.observe("units", 0.97, answer("a"), answer("a"))
    for i in range(10):
        v.observe("units", 0.85, answer("a"), answer("b" if i < 3 else "a"))
    assert v.confident("units", 0.97)
    assert not v.confident("units", 0.85)  # 30% wrong in its own bin


def test_verifier_state_round_trips_and_serves_after_restore():
    a = answer("yes")
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    for _ in range(60):
        v.observe("faq", 0.93, a, a)
    v.observe("units", 0.95, a, answer("no"))
    state = v.state_dict()
    fresh = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    assert fresh.load_state(json_round_trip(state)) == 2
    assert fresh.decide("faq", 0.93) == "serve"
    assert fresh.decide("units", 0.95) == "verify"
    assert fresh.thresholds() == v.thresholds()


def test_verifier_restore_weight_discounts_old_labels():
    a = answer("yes")
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    for _ in range(60):
        v.observe("faq", 0.93, a, a)
    half = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    half.load_state(v.state_dict(), weight=0.05)  # 3 labels' worth: below min_bin_labels
    assert half.bins[("faq", v.bin_of(0.93))].correct == pytest.approx(3.0)
    assert half.decide("faq", 0.93) == "verify"
    with pytest.raises(ValueError):
        half.load_state(v.state_dict(), weight=1.5)


def test_verifier_rejects_a_different_bin_grid():
    v = VerifiedThreshold(min_sim=0.6)
    with pytest.raises(ValueError, match="bins"):
        VerifiedThreshold(min_sim=0.7).load_state(v.state_dict())


def json_round_trip(obj):
    import json

    return json.loads(json.dumps(obj))


def test_semantic_cache_snapshot_round_trip(tmp_path):
    a = answer("Open Settings, then reset.")
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    cache = SemanticCache(verifier=v)
    cache.put(body("How do I reset my password?"), a)
    for _ in range(60):
        v.observe("faq", 1.0, a, a)  # rewordings that differ only in case/punctuation
    path = tmp_path / "sem.jsonl"
    assert cache.save(path) == 1

    restored = SemanticCache(verifier=VerifiedThreshold(max_error=0.05, audit_rate=0.0))
    restored.put(body("convert 5 km to miles"), answer("3.11 miles"))  # live entry kept
    assert restored.load(path) == 1
    assert restored.verifier_bins_restored == 1 and len(restored) == 2
    hit = restored.get(body("how do i reset my password"), category="faq")
    assert hit is not None and hit[0] == a


def test_semantic_snapshot_skips_labels_from_another_grid_but_keeps_entries(tmp_path):
    cache = SemanticCache(verifier=VerifiedThreshold(min_sim=0.6))
    cache.put(body("hello there"), answer("hi"))
    cache.verifier.observe("faq", 0.9, answer("hi"), answer("hi"))
    cache.save(tmp_path / "s")
    other = SemanticCache(verifier=VerifiedThreshold(min_sim=0.7))
    assert other.load(tmp_path / "s") == 1 and other.verifier_bins_restored == 0
    assert SemanticCache().load(tmp_path / "missing") == 0
    (tmp_path / "bad").write_text('{"version": 9}\n')
    with pytest.raises(ValueError):
        SemanticCache().load(tmp_path / "bad")


def test_semantic_snapshot_trims_to_capacity(tmp_path):
    cache = SemanticCache(threshold=0.9)
    for i in range(5):
        cache.put(body(f"question number {i}"), answer(str(i)))
    cache.save(tmp_path / "s")
    small = SemanticCache(threshold=0.9, max_entries=3)
    assert small.load(tmp_path / "s") == 3
    assert small.get(body("question number 4")) is not None
    assert small.get(body("question number 0")) is None


def test_bin_of_is_stable_a_few_ulps_below_an_edge():
    v = VerifiedThreshold(max_error=0.05, audit_rate=0.0)
    assert v.bin_of(0.9999999999999996) == v.bin_of(1.0)
    assert v.bin_of(0.7 + 0.02 * 3 - 1e-15) == v.bin_of(0.7 + 0.02 * 3) == 3
