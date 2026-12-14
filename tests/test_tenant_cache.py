from posteriorcache.cache import LRUPrefixCache, TenantFairCache
from posteriorcache.costmodel import CostModel
from posteriorcache.schedulers import ContinuousBatcher
from posteriorcache.simulator import simulate
from posteriorcache.workload import Request, merge_tenants, poisson_workload


def req(tenant, pid, size=100):
    return Request(0, 0.0, pid, size, 1, 1, tenant=tenant)


def test_noisy_tenant_evicts_itself_once_over_share():
    c = TenantFairCache(400)
    for pid in (1, 2):
        c.insert(req("quiet", pid), 0)
    for pid in range(100, 110):  # flood of one-off prefixes
        c.insert(req("noisy", pid), 0)
    assert c.lookup(req("quiet", 1), 1) == 100
    assert c.lookup(req("quiet", 2), 1) == 100
    assert c.evictions_by_tenant.get("quiet", 0) == 0


def test_idle_capacity_is_usable_by_one_tenant():
    c = TenantFairCache(400)
    for pid in range(4):
        c.insert(req("solo", pid), 0)
    assert c.used_tokens == 400


def test_weights_change_shares():
    c = TenantFairCache(300, weights={"gold": 2.0})
    c.insert(req("gold", 1), 0)
    assert c.share("gold") == 300  # only active tenants count
    c.insert(req("free", 2), 0)
    assert c.share("gold") == 200 and c.share("free") == 100


def test_merge_tenants_keeps_prefixes_disjoint():
    a = poisson_workload(50, 5, n_prefixes=3, seed=1)
    b = poisson_workload(50, 5, n_prefixes=3, seed=2)
    merged = merge_tenants({"a": a, "b": b})
    assert len(merged) == 100
    pa = {r.prefix_id for r in merged if r.tenant == "a"}
    pb = {r.prefix_id for r in merged if r.tenant == "b"}
    assert not pa & pb
    assert [r.arrival_time for r in merged] == sorted(r.arrival_time for r in merged)


def tenant_hit_rate(out, tenant):
    rs = [r for r in out if r.tenant == tenant]
    return sum(r.cached_tokens for r in rs) / sum(r.prompt_len for r in rs)


def test_fair_cache_protects_quiet_tenant_in_simulation():
    quiet = poisson_workload(300, 1.0, n_prefixes=2, prefix_len=1024, seed=1)
    noisy = poisson_workload(900, 3.0, n_prefixes=1, prefix_len=1024, one_off_frac=1.0, seed=2)
    reqs = merge_tenants({"quiet": quiet, "noisy": noisy})
    cm = CostModel()
    shared = simulate(reqs, ContinuousBatcher(64), cm, LRUPrefixCache(4096))
    fair = simulate(reqs, ContinuousBatcher(64), cm, TenantFairCache(4096))
    assert tenant_hit_rate(fair, "quiet") > tenant_hit_rate(shared, "quiet") + 0.2
