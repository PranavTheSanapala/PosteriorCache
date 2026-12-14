import pytest

from posteriorcache.gateway.semantic import NgramEmbedder, SemanticCache, cosine, split_request


def body(text, system="You are helpful.", model="m"):
    return {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
    }


def test_embedder_similarity_orders_sensibly():
    e = NgramEmbedder()
    a = e("How do I reset my password?")
    b = e("how do i reset my password")
    c = e("What is the capital of France?")
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, b) > 0.95
    assert cosine(a, c) < 0.3


def test_near_duplicate_hits_and_unrelated_misses():
    cache = SemanticCache(threshold=0.85)
    cache.put(body("How do I reset my password?"), {"answer": "reset"})
    hit = cache.get(body("how do I reset my pasword"))
    assert hit is not None and hit[0] == {"answer": "reset"} and hit[1] >= 0.85
    assert cache.get(body("How do I delete my account?")) is None


def test_different_context_never_matches():
    cache = SemanticCache(threshold=0.5)
    cache.put(body("hello there"), {"a": 1})
    assert cache.get(body("hello there", system="You are a pirate.")) is None
    assert cache.get(body("hello there", model="other")) is None


def test_only_plain_user_turns_are_handled():
    assert split_request({"messages": [{"role": "assistant", "content": "x"}]}) is None
    assert split_request({"messages": [{"role": "user", "content": [{"type": "text"}]}]}) is None


def test_lru_bound():
    cache = SemanticCache(max_entries=2)
    for q in ("alpha question", "beta question", "gamma question"):
        cache.put(body(q), {"q": q})
    assert len(cache) == 2
    assert cache.get(body("alpha question")) is None
