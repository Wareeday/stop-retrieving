import numpy as np
import pytest

from stopret.evaluation import (
    fixed_points,
    frontier_auc,
    outcome,
    paired_bootstrap_vs_fixed,
    recall_at_budget,
    upper_hull,
)


@pytest.mark.parametrize("hop", [0, -1, 3])
def test_outcome_rejects_out_of_range_hops(hop):
    with pytest.raises(ValueError, match=rf"stops.*{hop}.*1.*2"):
        outcome(np.array([[False, True]]), np.array([hop]))


@pytest.mark.parametrize("stops", [np.array([1, 2]), np.array([[1]])])
def test_outcome_requires_one_stop_per_question(stops):
    with pytest.raises(ValueError, match="one stop per question"):
        outcome(np.array([[False, True]]), stops)


def test_outcome_rejects_fractional_stops():
    with pytest.raises(ValueError, match="integer"):
        outcome(np.array([[False, True]]), np.array([1.5]))


def test_full_support_recall_on_known_rankings():
    # One passage per hop. The second question needs both documents.
    rankings = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    gold = [{1}, {4, 6}, {8}, {13}]
    sufficient = np.array([
        [required.issubset(ranking[:k]) for k in range(1, 4)]
        for ranking, required in zip(rankings, gold)
    ])

    assert fixed_points(sufficient) == [(1.0, 0.25), (2.0, 0.5), (3.0, 0.75)]
    assert outcome(sufficient, np.array([1, 2, 2, 3])) == (2.0, 0.5)
    assert outcome(sufficient[-1:], np.array([3])) == (3.0, 0.0)


def test_outcome_uses_one_indexed_stops():
    sufficient = np.array([[False, True], [False, True]])
    assert outcome(sufficient, np.array([1, 2])) == (1.5, 0.5)


def test_recall_at_budget_uses_best_recall_at_tied_cost():
    points = [(1, 0.25), (2, 0.50), (2, 0.75), (3, 1.0)]
    for curve in (points, points[::-1]):
        # At two hops the better point wins. Both neighbouring segments
        # interpolate through 0.75, regardless of the order of the tie.
        assert recall_at_budget(curve, 2) == 0.75
        assert recall_at_budget(curve, 1.5) == 0.50
        assert recall_at_budget(curve, 2.5) == 0.875


@pytest.mark.parametrize(
    "evaluate", [upper_hull, lambda points: recall_at_budget(points, 1),
                 lambda points: frontier_auc(points, 2)]
)
def test_frontier_helpers_reject_empty_points(evaluate):
    with pytest.raises(ValueError, match="points"):
        evaluate([])


@pytest.mark.parametrize("n_boot", [0, -1])
def test_bootstrap_requires_at_least_one_draw(n_boot):
    with pytest.raises(ValueError, match="n_boot"):
        paired_bootstrap_vs_fixed(lambda idx: np.ones_like(idx), np.array([[True]]), n_boot)


def test_one_bootstrap_draw_is_valid():
    result = paired_bootstrap_vs_fixed(lambda idx: np.ones_like(idx), np.array([[True]]), 1)
    assert result["diff"] == result["diff_lo"] == result["diff_hi"] == 0.0
