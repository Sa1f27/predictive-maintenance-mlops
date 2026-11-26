"""
SCANIA's cost of each decision, from the 2024 IDA Industrial Challenge (documentation/2024_IDA_challenge_v2.pdf).
Row: the true warning window. Column: the window predicted. An unnecessary workshop check costs 7 to 10; a missed
or late alarm, which can mean a breakdown or a replanned transport mission, costs 200 to 500.
"""

import numpy as np
import numpy.typing as npt

COST = np.array(
    [
        [0, 7, 8, 9, 10],
        [200, 0, 7, 8, 9],
        [300, 200, 0, 7, 8],
        [400, 300, 200, 0, 7],
        [500, 400, 300, 200, 0],
    ],
    dtype=np.float64,
)

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


def total_cost(y_true: Ints, y_pred: Ints) -> float:
    return float(COST[y_true, y_pred].sum())


def decide(probs: Floats) -> Ints:
    """
    The Bayes-optimal alert: for each vehicle, the window whose expected cost under its predicted window
    probabilities is lowest. No threshold is fitted, so there is nothing to overfit; it relies on the model's
    probabilities being calibrated, which the evaluation checks.
    """
    expected = probs @ COST  # expected cost of predicting each window
    return np.asarray(expected.argmin(axis=1), dtype=np.int64)


def savings_interval(
    y_true: Ints, y_pred: Ints, draws: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """
    Share of the "never alert" cost saved, with a bootstrap interval over vehicles: (estimate, low, high).
    Never alerting is the honest baseline: it is what a fleet without predictive maintenance pays.
    """
    per_vehicle_model = COST[y_true, y_pred]
    per_vehicle_never = COST[y_true, 0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(draws, len(y_true)))
    never = per_vehicle_never[idx].sum(axis=1)
    # A resample with no failing vehicle has nothing to save; it is skipped rather than counted as 0/0.
    keep = never > 0
    saved = 1.0 - per_vehicle_model[idx][keep].sum(axis=1) / never[keep]
    tail = (1.0 - level) / 2.0
    estimate = 1.0 - per_vehicle_model.sum() / per_vehicle_never.sum()
    return float(estimate), float(np.quantile(saved, tail)), float(np.quantile(saved, 1.0 - tail))
