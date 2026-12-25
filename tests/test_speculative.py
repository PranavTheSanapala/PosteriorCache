import pytest

from posteriorcache.costmodel import CostModel
from posteriorcache.speculative import SpeculativeDecoding, best_k


def test_expected_tokens_matches_closed_form():
    assert SpeculativeDecoding(k=4, alpha=0.0).expected_tokens() == pytest.approx(1.0)
    assert SpeculativeDecoding(k=4, alpha=1.0).expected_tokens() == 5.0
    s = SpeculativeDecoding(k=3, alpha=0.5)
    assert s.expected_tokens() == pytest.approx(1 + 0.5 + 0.25 + 0.125)


def test_sampled_mean_matches_expectation():
    s = SpeculativeDecoding(k=4, alpha=0.7, seed=1)
    draws = [s.sample_tokens() for _ in range(20000)]
    assert min(draws) >= 1 and max(draws) <= 5
    assert sum(draws) / len(draws) == pytest.approx(s.expected_tokens(), rel=0.02)


def test_speedup_shrinks_with_batch_size():
    cm = CostModel()
    s = SpeculativeDecoding(k=4, alpha=0.8)
    small = s.speedup(cm, 1, 128)
    large = s.speedup(cm, 256, 256 * 128)
    assert small > 2.0
    assert large < 1.0  # short contexts at scale: compute-bound verify loses


def test_long_context_keeps_speculation_profitable_at_scale():
    # MagicDec: long KV keeps decode memory bound even at large batch.
    cm = CostModel()
    s = SpeculativeDecoding(k=4, alpha=0.7)
    assert s.speedup(cm, 256, 256 * 32000) > 1.8
    assert s.speedup(cm, 256, 256 * 32000) > s.speedup(cm, 256, 256 * 1000)


def test_low_acceptance_is_a_loss():
    assert SpeculativeDecoding(k=4, alpha=0.1).speedup(CostModel(), 1, 500) < 1.0


def test_best_k_prefers_longer_drafts_for_easy_text_and_none_at_scale():
    cm = CostModel()
    k_easy, gain_easy = best_k(0.9, cm, 1, 500)
    k_hard, _ = best_k(0.5, cm, 1, 500)
    assert k_easy > k_hard and gain_easy > 1.5
    assert best_k(0.5, cm, 256, 256 * 128) == (0, 1.0)


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        SpeculativeDecoding(k=0)
    with pytest.raises(ValueError):
        SpeculativeDecoding(alpha=1.5)


# --- adaptive draft length -------------------------------------------------

from dataclasses import dataclass as _dc  # noqa: E402

from posteriorcache.speculative import AdaptiveSpeculation, expected_tokens  # noqa: E402


@_dc
class _R:
    category: str = "default"


def test_expected_tokens_function_handles_k_zero():
    assert expected_tokens(0.9, 0) == 1.0
    assert expected_tokens(0.5, 3) == pytest.approx(1.875)


def test_step_time_with_k_zero_is_plain_decode():
    cm = CostModel()
    s = SpeculativeDecoding(k=4, alpha=0.7)
    assert s.step_time(cm, 8, 8000, k=0) == cm.decode_step_time(8, 8000)
    assert s.step_time(cm, 8, 8000) > s.step_time(cm, 8, 8000, k=1)


def test_fixed_policy_samples_per_category_alpha():
    s = SpeculativeDecoding(k=4, alpha=0.0, alpha_by_category={"code": 1.0}, seed=0)
    assert s.sample_for(_R("code"), 4) == 5
    assert s.sample_for(_R("chat"), 4) == 1
    assert s.choose_k(CostModel(), 1, 100, [_R()]) == 4


def test_posterior_learns_category_acceptance():
    ad = AdaptiveSpeculation(alpha_by_category={"code": 0.9, "prose": 0.3}, seed=2)
    assert ad.alpha_estimate("code") == pytest.approx(0.5)  # Beta(1,1) prior
    for _ in range(3000):
        for cat in ("code", "prose"):
            r = _R(cat)
            ad.observe(r, 4, ad.sample_for(r, 4) - 1)
    assert ad.alpha_estimate("code") == pytest.approx(0.9, abs=0.02)
    assert ad.alpha_estimate("prose") == pytest.approx(0.3, abs=0.02)


def test_adaptive_picks_long_drafts_for_easy_text_and_none_at_scale():
    cm = CostModel()
    oracle = AdaptiveSpeculation(
        alpha_by_category={"code": 0.9, "prose": 0.3}, policy="oracle", max_draft=8
    )
    k_code = oracle.choose_k(cm, 1, 500, [_R("code")])
    k_prose = oracle.choose_k(cm, 1, 500, [_R("prose")])
    assert k_code > k_prose >= 0
    big = [_R("prose")] * 256
    assert oracle.choose_k(cm, 256, 256 * 128, big) == 0
    assert oracle.k_hist[0] >= 1
    # Matches the analytic best_k for a single-category batch.
    assert k_code == best_k(0.9, cm, 1, 500, max_k=8)[0]


def test_decay_forgets_old_evidence():
    ad = AdaptiveSpeculation(decay=0.9)
    for _ in range(200):
        ad.observe(_R(), 4, 4)  # all accepted
    for _ in range(200):
        ad.observe(_R(), 4, 0)  # all rejected
    assert ad.alpha_estimate("default") < 0.2


def test_adaptive_rejects_bad_params():
    for kw in ({"max_draft": 0}, {"prior_a": 0}, {"decay": 0}, {"policy": "x"}):
        with pytest.raises(ValueError):
            AdaptiveSpeculation(**kw)
    with pytest.raises(ValueError):
        SpeculativeDecoding(alpha_by_category={"a": 1.5})


from posteriorcache.speculative import PerRequestSpeculation  # noqa: E402


def test_step_time_ks_matches_uniform_step_time():
    cm = CostModel()
    s = SpeculativeDecoding(k=4)
    for k in (0, 1, 4):
        assert s.step_time_ks(cm, 8, 4000, [k] * 8) == pytest.approx(s.step_time(cm, 8, 4000, k))
    # Padded rows verify the longest draft.
    assert s.step_time_ks(cm, 8, 4000, [3] * 5) == pytest.approx(s.step_time(cm, 8, 4000, 3))
    # Mixed drafts cost less than everyone drafting the max.
    assert s.step_time_ks(cm, 4, 4000, [6, 0, 0, 0]) < s.step_time(cm, 4, 4000, 6)


def test_default_choose_ks_is_batch_wide():
    s = SpeculativeDecoding(k=3)
    assert s.choose_ks(CostModel(), 2, 100, [_R("a"), _R("b")]) == [3, 3]


def test_per_request_gives_code_long_drafts_and_creative_none():
    cm = CostModel()
    alpha = {"code": 0.9, "creative": 0.2}
    per = PerRequestSpeculation(alpha_by_category=alpha, policy="oracle")
    batch = [_R("code")] * 32 + [_R("creative")] * 32
    ks = per.choose_ks(cm, 64, 64 * 1000, batch)
    assert ks[0] >= 3 and ks[-1] == 0
    assert per.k_hist_by_category["creative"][0] == 32
    # Never worse than the best batch-wide k on its own objective.
    wide = AdaptiveSpeculation(alpha_by_category=alpha, policy="oracle")
    k = wide.choose_k(cm, 64, 64 * 1000, batch)

    def rate(kk):
        toks = sum(expected_tokens(alpha[r.category], x) for r, x in zip(batch, kk, strict=True))
        return toks / per.step_time_ks(cm, 64, 64 * 1000, kk)

    assert rate(ks) > rate([k] * 64)


def test_per_request_single_category_matches_batch_wide():
    cm = CostModel()
    for alpha, bs in ((0.9, 1), (0.6, 16), (0.3, 256)):
        a = {"x": alpha}
        per = PerRequestSpeculation(alpha_by_category=a, policy="oracle")
        wide = AdaptiveSpeculation(alpha_by_category=a, policy="oracle")
        batch = [_R("x")] * bs
        assert per.choose_ks(cm, bs, bs * 500, batch) == [
            wide.choose_k(cm, bs, bs * 500, batch)
        ] * bs


def test_per_request_rejects_bad_params():
    with pytest.raises(ValueError):
        PerRequestSpeculation(max_iters=0)
    with pytest.raises(ValueError):
        PerRequestSpeculation(max_slowdown=-0.1)


def _tpot(spec, cm, bs, kv, batch, ks, alpha):
    t = spec.step_time_ks(cm, bs, kv, ks)
    return {r.category: t / expected_tokens(alpha[r.category], k) for r, k in zip(batch, ks, strict=True)}


def test_fairness_cap_bounds_every_category_slowdown():
    cm = CostModel()
    alpha = {"code": 0.9, "chat": 0.65, "creative": 0.3}
    batch = [_R("code")] * 40 + [_R("chat")] * 40 + [_R("creative")] * 40
    bs, kv = 120, 120 * 800
    wide = AdaptiveSpeculation(alpha_by_category=alpha, policy="oracle")
    k = wide.choose_k(cm, bs, kv, batch)
    base = _tpot(wide, cm, bs, kv, batch, [k] * bs, alpha)

    free = PerRequestSpeculation(alpha_by_category=alpha, policy="oracle")
    free_ks = free.choose_ks(cm, bs, kv, batch)
    assert _tpot(free, cm, bs, kv, batch, free_ks, alpha)["creative"] > 1.1 * base["creative"]

    for slack in (0.0, 0.05, 0.2):
        fair = PerRequestSpeculation(alpha_by_category=alpha, policy="oracle", max_slowdown=slack)
        ks = fair.choose_ks(cm, bs, kv, batch)
        got = _tpot(fair, cm, bs, kv, batch, ks, alpha)
        for c in alpha:
            assert got[c] <= (1 + slack) * base[c] * (1 + 1e-9)


def test_fairness_cap_large_slack_matches_unconstrained():
    cm = CostModel()
    alpha = {"code": 0.9, "creative": 0.2}
    batch = [_R("code")] * 32 + [_R("creative")] * 32
    free = PerRequestSpeculation(alpha_by_category=alpha, policy="oracle")
    loose = PerRequestSpeculation(alpha_by_category=alpha, policy="oracle", max_slowdown=10.0)
    assert loose.choose_ks(cm, 64, 64000, batch) == free.choose_ks(cm, 64, 64000, batch)
