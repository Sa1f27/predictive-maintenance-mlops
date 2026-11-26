"""From a survival curve to SCANIA's five warning windows."""

import numpy as np
import numpy.typing as npt

from predmaint.data.schema import WINDOW_EDGES

# Survival is evaluated at the window edges, nearest to the failure first: 6, 12, 24, 48 time steps.
HORIZONS = tuple(sorted(WINDOW_EDGES))

Floats = npt.NDArray[np.float64]


def window_probs(survival_at_horizons: Floats) -> Floats:
    """
    Columns of `survival_at_horizons` are S(6), S(12), S(24), S(48) for each vehicle. The window probabilities are
    the probability mass between consecutive horizons, in class order 0..4:
    class 0 = S(48), 1 = S(24) - S(48), 2 = S(12) - S(24), 3 = S(6) - S(12), 4 = 1 - S(6).
    """
    s = np.clip(np.minimum.accumulate(survival_at_horizons, axis=1), 0.0, 1.0)  # survival never increases
    s6, s12, s24, s48 = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
    probs = np.column_stack([s48, s24 - s48, s12 - s24, s6 - s12, 1.0 - s6])
    return np.asarray(np.clip(probs, 0.0, 1.0), dtype=np.float64)
