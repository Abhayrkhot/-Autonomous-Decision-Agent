import math

import pytest

from evals.metrics import (
    bootstrap_ci,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_p,
    percentile,
    recall_at_k,
)


def test_ranking_metrics_by_hand():
    relevant = {"a": 1, "c": 1}
    ranked = ["b", "a", "c", "d"]
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(ranked, relevant) == pytest.approx(expected_dcg / ideal)
    assert ndcg_at_k(["a", "c"], relevant) == pytest.approx(1.0)
    assert ndcg_at_k(ranked, {}) == 0.0
    assert recall_at_k(ranked, relevant, k=2) == 0.5
    assert recall_at_k(ranked, {}) == 0.0
    assert mrr_at_k(ranked, relevant) == 0.5
    assert mrr_at_k(["x", "y"], relevant) == 0.0
    assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}) < 1.0


def test_percentile_and_intervals():
    assert percentile([], 0.5) is None
    assert percentile([4, 1, 3, 2], 0.5) == 2.5
    assert percentile([1, 2, 3, 4, 5], 0.95) == pytest.approx(4.8)
    assert bootstrap_ci([]) is None
    low, high = bootstrap_ci([1.0, 0.0] * 50)
    assert low < 0.5 < high
    assert paired_bootstrap_p([1.0] * 30, [0.0] * 30) < 0.01
    assert paired_bootstrap_p([0.5, 0.4, 0.6] * 10, [0.4, 0.6, 0.5] * 10) > 0.5
    with pytest.raises(ValueError):
        paired_bootstrap_p([1.0], [])
