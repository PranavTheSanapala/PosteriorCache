from softmaxx.gateway.response_cache import ResponseCache, is_cacheable, request_key


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def body(text="hi", **kw):
    return {"model": "m", "messages": [{"role": "user", "content": text}], "temperature": 0, **kw}


def test_key_ignores_field_order_and_irrelevant_fields():
    a = {"temperature": 0, "model": "m", "messages": [{"content": "x", "role": "user"}]}
    b = {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 0, "user": "u"}
    assert request_key(a) == request_key(b)
    assert request_key(body("a")) != request_key(body("b"))


def test_key_covers_every_option_that_can_change_the_answer():
    base = request_key(body())
    for option in (
        {"max_completion_tokens": 5}, {"reasoning_effort": "high"}, {"logprobs": True},
        {"presence_penalty": 1}, {"logit_bias": {"5": -100}}, {"some_future_option": 1},
    ):
        assert request_key(body(**option)) != base, option
    for option in (
        {"stream_options": {"include_usage": True}}, {"metadata": {"a": "b"}}, {"store": True},
        {"prompt_cache_key": "k"}, {"stop": None},
    ):
        assert request_key(body(**option)) == base, option


def test_max_tokens_spellings_share_a_key():
    old, new = body(max_tokens=5), body(max_completion_tokens=5)
    assert request_key(old) == request_key(new) != request_key(body(max_completion_tokens=6))


def test_only_deterministic_requests_are_cacheable():
    assert is_cacheable(body())
    assert not is_cacheable({**body(), "temperature": 0.7})
    assert not is_cacheable({"messages": []})  # default temperature is 1
    assert is_cacheable({**body(), "stream": True})
    assert request_key({**body(), "stream": True}) == request_key(body())
    assert not is_cacheable({**body(), "n": 2})
    for one in (1, None):  # both spell the default
        assert is_cacheable({**body(), "n": one})
        assert request_key({**body(), "n": one}) == request_key(body())


def test_hit_miss_ttl_and_lru():
    clock = FakeClock()
    c = ResponseCache(max_entries=2, ttl_s=10, clock=clock)
    assert c.get("a") is None
    c.put("a", {"r": 1})
    assert c.get("a") == {"r": 1}
    c.put("b", {"r": 2})
    assert c.get("a") == {"r": 1}  # a is now more recent than b
    c.put("c", {"r": 3})  # evicts b
    assert c.get("b") is None and c.get("a") == {"r": 1}
    clock.t = 11
    assert c.get("a") is None  # expired
    assert c.stats()["hits"] == 3


def test_admission_learns_to_skip_one_off_category():
    clock = FakeClock()
    c = ResponseCache(admission_threshold=0.5, horizon=10, clock=clock)
    for i in range(30):
        clock.t += 1
        for key, cat in (("faq", "chat"), (f"job-{i}", "batch")):
            if c.get(key, cat) is None:
                c.put(key, {"k": key}, cat)
    assert c.get("faq", "chat") is not None
    assert c.rejected > 10


def test_peek_is_read_only():
    clock = FakeClock()
    cache = ResponseCache(max_entries=2, ttl_s=10, clock=clock)
    assert cache.peek("a") is None
    cache.put("a", {"id": "1"})
    cache.put("b", {"id": "2"})
    clock.t = 3
    assert cache.peek("a") == 3
    assert cache.peek("a", max_age=2) is None
    assert (cache.hits, cache.misses, cache.stale) == (0, 0, 0)
    cache.put("c", {"id": "3"})  # peek did not refresh "a": it is still LRU
    assert cache.peek("a") is None and cache.peek("b") == 3
    clock.t = 11
    assert cache.peek("b") is None and len(cache) == 2  # expired, not removed


def test_mock_backend_honours_max_completion_tokens():
    import asyncio

    from softmaxx.gateway.backends import MockBackend

    out = asyncio.run(MockBackend(time_scale=0).complete(body(max_completion_tokens=7)))
    assert out["usage"]["completion_tokens"] == 7


def test_a_flood_of_different_questions_does_not_grow_the_reuse_model():
    now = [0.0]
    cache = ResponseCache(max_entries=5, horizon=1, clock=lambda: now[0])
    for i in range(500):
        now[0] = i * 2.0
        cache.lookup(f"question {i}")
    assert len(cache.model._keys) == 50
