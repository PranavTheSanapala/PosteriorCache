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
