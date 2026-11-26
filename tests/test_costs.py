import numpy as np
import pytest

from predmaint.models.costs import COST, decide, savings_interval, total_cost
from predmaint.models.windows import window_probs


def test_cost_matrix_matches_the_challenge_document() -> None:
    assert np.all(np.diag(COST) == 0)
    assert COST[0, 1:].tolist() == [7, 8, 9, 10]  # unnecessary checks are cheap
    assert COST[1:, 0].tolist() == [200, 300, 400, 500]  # missed failures are expensive


def test_total_cost() -> None:
    y_true = np.array([0, 4, 2])
    y_pred = np.array([0, 0, 3])
    assert total_cost(y_true, y_pred) == 500 + 7


def test_decide_is_bayes_optimal() -> None:
    # 5% chance of imminent failure: an alarm costs about 10 x 0.95, missing it about 500 x 0.05. Alert.
    p = np.array([[0.95, 0.0, 0.0, 0.0, 0.05]])
    assert decide(p).item() == 4
    # 1% chance: expected cost of missing (5) is below the false-alarm cost (about 9.9). Stay quiet.
    p = np.array([[0.99, 0.0, 0.0, 0.0, 0.01]])
    assert decide(p).item() == 0


def test_savings_against_never_alerting() -> None:
    y_true = np.array([0, 0, 4, 4])
    y_pred = np.array([0, 4, 4, 0])  # one false alarm (10), one caught (0), one missed (500)
    estimate, low, high = savings_interval(y_true, y_pred, draws=500)
    assert estimate == pytest.approx(1 - 510 / 1000)
    assert low <= estimate <= high


def test_window_probs_sum_to_one_and_follow_the_curve() -> None:
    s = np.array([[0.9, 0.8, 0.7, 0.6]])  # S(6), S(12), S(24), S(48)
    p = window_probs(s)
    assert p.sum() == pytest.approx(1.0)
    assert p[0].tolist() == pytest.approx([0.6, 0.1, 0.1, 0.1, 0.1])


def test_window_probs_repair_a_rising_curve() -> None:
    # A model can output S(12) > S(6); survival cannot rise, so it is clipped and probabilities stay valid.
    p = window_probs(np.array([[0.7, 0.8, 0.6, 0.5]]))
    assert np.all(p >= 0)
    assert p.sum() == pytest.approx(1.0)
