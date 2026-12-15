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
