import pytest

from posteriorcache.gateway.tenants import (
    ANONYMOUS,
    RateLimited,
    TenantLimiter,
    TokenBucket,
    UnknownKey,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_token_bucket_refills_up_to_capacity():
    b = TokenBucket(rate=2.0, capacity=4.0, now=0.0)
    b.level = 0.0
    b.refill(1.0)
    assert b.level == 2.0
    b.refill(10.0)
    assert b.level == 4.0
    assert b.wait_for(5.0) == pytest.approx(0.5)


def test_identify_by_header_key_or_anonymous():
    lim = TenantLimiter()
    assert lim.identify({}) == ANONYMOUS
    assert lim.identify({"authorization": "Bearer sk-1"}) == "sk-1"
    assert lim.identify({"x-posteriorcache-tenant": "team-a", "authorization": "Bearer sk-1"}) == "team-a"


def test_key_table_maps_and_rejects_unknown_keys():
    lim = TenantLimiter(api_keys={"sk-a": "alice"})
    assert lim.identify({"authorization": "Bearer sk-a"}) == "alice"
    with pytest.raises(UnknownKey):
        lim.identify({"authorization": "Bearer sk-x"})
    with pytest.raises(UnknownKey):
        lim.identify({"x-posteriorcache-tenant": "alice"})  # header can't impersonate


def test_request_bucket_throttles_burst_then_refills():
    clock = FakeClock()
    lim = TenantLimiter(rps=2, burst=3, clock=clock)
    for _ in range(3):
        lim.admit("a")
    with pytest.raises(RateLimited) as exc:
        lim.admit("a")
    assert exc.value.reason == "requests"
    assert exc.value.retry_after == pytest.approx(0.5)
    lim.admit("b")  # other tenants are unaffected
    clock.now = 0.5
    lim.admit("a")
    assert lim.usage["a"].requests == 4 and lim.usage["a"].throttled == 1


def test_token_budget_charges_only_backend_outcomes():
    clock = FakeClock()
    lim = TenantLimiter(tokens_per_minute=600, clock=clock)  # 10 tokens/s
    lim.admit("a")
    lim.check_budget("a")
    lim.record("a", "miss", 500)
    lim.record("a", "hit", 500)  # free: answered from cache
    lim.check_budget("a")  # 100 left
    lim.record("a", "miss", 300)  # overdraw to -200
    with pytest.raises(RateLimited) as exc:
        lim.check_budget("a")
    assert exc.value.reason == "tokens"
    assert exc.value.retry_after == pytest.approx(20.1)
    clock.now = 21.0
    lim.check_budget("a")
    s = lim.stats()["a"]
    assert s["backend_tokens"] == 800 and s["saved_tokens"] == 500
    assert s["by_outcome"] == {"miss": 2, "hit": 1}


def test_overrides_give_a_tenant_its_own_limits():
    lim = TenantLimiter(rps=1, burst=1, overrides={"vip": {"rps": 100, "burst": 100}}, clock=FakeClock())
    lim.admit("free")
    with pytest.raises(RateLimited):
        lim.admit("free")
    for _ in range(50):
        lim.admit("vip")


def test_no_limits_means_accounting_only():
    lim = TenantLimiter(clock=FakeClock())
    for _ in range(1000):
        lim.admit("a")
        lim.check_budget("a")
    lim.record("a", "miss", 10)
    assert lim.stats()["a"]["requests"] == 1000
    assert "token_budget_remaining" not in lim.stats()["a"]
