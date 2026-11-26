"""
Data and prediction drift against the population the model was evaluated on.

The reference is the training holdout: random cut points of trucks the model never saw, which is what a live fleet
looks like (trucks at every age), unlike the validation and test sets, which are cut at one point each. For every
numeric model feature it stores decile bin edges and the reference share per bin, plus the same for the model's own
output (risk within 48 steps). It travels inside the serving bundle, so monitoring needs no training data.

Live, the monitor keeps the last few thousand scored feature rows and compares their bin shares with the reference
using the population stability index (PSI): below 0.1 is stable, 0.1 to 0.25 a moderate shift, above 0.25 a
significant one. These are the conventional credit-risk thresholds; they are a screening rule, not a test, and the
live rows are serially correlated (the same trucks over time), so the thresholds are not read as p-values.

Two verdicts, because they call for different actions:
    feature shift   a few features moved, the fleet and the model's output did not: most likely a sensor or data
                    problem (a recalibrated counter, a unit change). Investigate the data; retraining on it would
                    teach the model the fault.
    drift           a broad share of features moved, or the model's output did: the population the model serves
                    has changed. A retraining candidate.
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

BINS = 10
MODERATE, SIGNIFICANT = 0.1, 0.25
WINDOW = 2_000  # live rows compared with the reference
MIN_SAMPLES = 400  # fewer than this and PSI on deciles is mostly noise
DRIFT_SHARE = 0.2  # drift is declared when this share of features shifts significantly...
PREDICTION = "risk_48"  # ...or when the model's output itself shifts significantly
_FLOOR = 1e-4  # an empty bin would make PSI infinite

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Profile:
    """One variable's reference distribution: inner bin edges, then the share per bin with a last bin for missing."""

    name: str
    edges: list[float]
    shares: list[float]

    def counts(self, values: Floats) -> Floats:
        missing = ~np.isfinite(values)
        bins = np.searchsorted(np.asarray(self.edges), values[~missing], side="right")
        counts = np.bincount(bins, minlength=len(self.edges) + 1).astype(np.float64)
        return np.append(counts, missing.sum())


def profile(name: str, values: Floats) -> Profile:
    finite = values[np.isfinite(values)]
    quantiles = np.quantile(finite, np.linspace(0, 1, BINS + 1)[1:-1]) if finite.size else np.array([])
    edges = np.unique(quantiles)  # counters that are mostly zero give repeated deciles
    prof = Profile(name, edges.tolist(), [])
    counts = prof.counts(values)
    return Profile(name, edges.tolist(), (counts / max(counts.sum(), 1.0)).tolist())


def psi(expected: Floats, actual_counts: Floats) -> float:
    actual = actual_counts / max(actual_counts.sum(), 1.0)
    e, a = np.maximum(expected, _FLOOR), np.maximum(actual, _FLOOR)
    return float(np.sum((a - e) * np.log(a / e)))


def level(value: float) -> str:
    return "significant" if value >= SIGNIFICANT else "moderate" if value >= MODERATE else "stable"


def build_reference(table: pl.DataFrame, features: list[str], risk: Floats) -> dict[str, Any]:
    """The reference profile saved in the serving bundle."""
    profiles = [profile(f, table[f].cast(pl.Float64).to_numpy()) for f in features]
    profiles.append(profile(PREDICTION, risk))
    return {"rows": table.height, "profiles": [p.__dict__ for p in profiles]}


@dataclass(frozen=True)
class DriftStatus:
    samples: int
    status: str  # "insufficient data", "stable", "feature shift" or "drift"
    drift_share: float
    prediction_psi: float
    features: list[tuple[str, float]]  # every feature's PSI, largest first

    def as_dict(self, top: int = 15) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "status": self.status,
            "drift_share": round(self.drift_share, 4),
            "prediction_psi": round(self.prediction_psi, 4),
            "prediction_level": level(self.prediction_psi),
            "thresholds": {"moderate": MODERATE, "significant": SIGNIFICANT, "drift_share": DRIFT_SHARE},
            "top_features": [{"feature": f, "psi": round(v, 4), "level": level(v)} for f, v in self.features[:top]],
        }


class DriftMonitor:
    def __init__(self, reference: dict[str, Any], window: int = WINDOW) -> None:
        profiles = [Profile(**p) for p in reference["profiles"]]
        self.prediction = next(p for p in profiles if p.name == PREDICTION)
        self.profiles = [p for p in profiles if p.name != PREDICTION]
        self.features = [p.name for p in self.profiles]
        self._rows: deque[Floats] = deque(maxlen=window)
        self._risk: deque[float] = deque(maxlen=window)

    def observe(self, table: pl.DataFrame, risk: list[float]) -> None:
        """Record scored rows. Features the table lacks are recorded as missing, which shows up as drift."""
        present = [
            pl.col(f).cast(pl.Float64) if f in table.columns else pl.lit(None, pl.Float64) for f in self.features
        ]
        matrix = table.select(present).to_numpy().astype(np.float64)
        self._rows.extend(matrix)
        self._risk.extend(risk)

    def status(self) -> DriftStatus:
        n = len(self._rows)
        if n == 0:
            return DriftStatus(0, "insufficient data", 0.0, 0.0, [])
        matrix = np.vstack(self._rows)
        scores = sorted(
            ((p.name, psi(np.asarray(p.shares), p.counts(matrix[:, j]))) for j, p in enumerate(self.profiles)),
            key=lambda kv: -kv[1],
        )
        share = sum(v >= SIGNIFICANT for _, v in scores) / max(len(scores), 1)
        pred = psi(np.asarray(self.prediction.shares), self.prediction.counts(np.asarray(self._risk)))
        if n < MIN_SAMPLES:
            state = "insufficient data"
        elif share >= DRIFT_SHARE or pred >= SIGNIFICANT:
            state = "drift"
        elif share > 0:
            state = "feature shift"
        else:
            state = "stable"
        return DriftStatus(n, state, share, pred if math.isfinite(pred) else 0.0, scores)

    def comparison(self, name: str) -> tuple[list[float], list[float], list[float]]:
        """Bin edges, reference shares and live shares of one variable, for the report."""
        prof = self.prediction if name == PREDICTION else self.profiles[self.features.index(name)]
        if name == PREDICTION:
            values = np.asarray(self._risk)
        else:
            values = np.vstack(self._rows)[:, self.features.index(name)] if self._rows else np.array([])
        counts = prof.counts(values)
        return prof.edges, prof.shares, (counts / max(counts.sum(), 1.0)).tolist()
