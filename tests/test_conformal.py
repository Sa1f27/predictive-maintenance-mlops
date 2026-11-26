import numpy as np
import pytest

from predmaint.models.conformal import calibrate, coverage_by_window


def _data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Noisy but informative probabilities: the true window gets extra weight."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 5, size=n)
    logits = rng.normal(size=(n, 5))
    logits[np.arange(n), labels] += 1.0
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probs, labels


def test_coverage_holds_per_window_on_new_data() -> None:
    """
    The guarantee is on average over calibration sets; any single draw varies by a few points. So coverage is
    averaged over independent calibration and test pairs, and must land on the target for every window.
    """
    runs = []
    for r in range(30):
        cal_p, cal_y = _data(2000, seed=2 * r)
        test_p, test_y = _data(2000, seed=2 * r + 1)
        runs.append(coverage_by_window(calibrate(cal_p, cal_y, alpha=0.1).predict(test_p), test_y))
    for k in range(5):
        assert np.mean([run[k] for run in runs]) == pytest.approx(0.9, abs=0.012), k


def test_an_unseen_window_is_always_included() -> None:
    probs = np.full((3, 5), 0.2)
    labels = np.array([0, 0, 1])
    conformal = calibrate(probs, labels, alpha=0.1)
    assert conformal.predict(probs)[:, 4].all()
