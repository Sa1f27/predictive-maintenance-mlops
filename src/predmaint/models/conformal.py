"""
Conformal prediction sets over the warning windows: "fails within 0 to 12 steps (window 3 or 4), with 90%
confidence".

Class-conditional (Mondrian) split conformal: each window gets its own threshold, calibrated on SCANIA's validation
vehicles, so the coverage holds for the rare failure windows too and not only on average over healthy trucks.
Validation and test were built the same way (random cut points, known windows), which is the exchangeability the
guarantee needs. Censored training data is not used here: calibrating on the trucks that happened to fail would bias
the sets.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from predmaint.data.schema import N_CLASSES

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class ConformalSets:
    alpha: float
    thresholds: Floats  # per window: a window is in the set when 1 - p(window) <= its threshold

    def predict(self, probs: Floats) -> Bools:
        return np.asarray((1.0 - probs) <= self.thresholds[None, :], dtype=np.bool_)


def calibrate(probs: Floats, labels: Ints, alpha: float = 0.1) -> ConformalSets:
    """Per window, the finite-sample corrected (1 - alpha) quantile of the scores 1 - p(true window)."""
    thresholds = np.ones(N_CLASSES)
    for k in range(N_CLASSES):
        scores = np.sort(1.0 - probs[labels == k, k])
        n = len(scores)
        if n == 0:
            continue  # never seen in calibration: always include it (threshold 1)
        rank = int(np.ceil((n + 1) * (1.0 - alpha)))
        thresholds[k] = 1.0 if rank > n else scores[rank - 1]
    return ConformalSets(alpha=alpha, thresholds=thresholds)


def coverage_by_window(sets: Bools, labels: Ints) -> dict[int, float]:
    return {k: float(sets[labels == k, k].mean()) for k in range(N_CLASSES) if np.any(labels == k)}
