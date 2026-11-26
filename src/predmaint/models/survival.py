"""
Four ways to predict the warning windows, behind one interface: `fit` on training cut points, then `window_probs`.

1. CoxModel: proportional hazards with a ridge penalty, the classic statistical baseline.
2. AftModel: XGBoost accelerated failure time, gradient boosting on (censored) log time to failure.
3. HazardModel: discrete-time hazard with LightGBM. One row per cut point and window the truck was at risk in,
   predicting "fails in this window, given it survived the earlier ones". Uses every censored truck correctly.
4. WindowClassifier: LightGBM straight on the five windows. It has to drop cut points whose window is unknown
   (censored within 48 steps), which is exactly what the survival models avoid.
"""

from typing import Protocol, Self

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl
import xgboost as xgb
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis

from predmaint.data.schema import N_CLASSES, SPEC_COLUMNS
from predmaint.models.data import feature_columns, numeric_columns, survival_array
from predmaint.models.windows import HORIZONS, window_probs

Floats = npt.NDArray[np.float64]
SEED = 42
MIN_TIME = 0.01  # a cut point at the very end of a study has duration 0; log time needs a floor


class WindowModel(Protocol):
    name: str

    def fit(self, train: pl.DataFrame) -> Self: ...

    def window_probs(self, table: pl.DataFrame) -> Floats: ...


def spec_codes(table: pl.DataFrame) -> pl.DataFrame:
    """Specifications are anonymised as "Cat<n>"; the number is the category code."""
    present = [c for c in SPEC_COLUMNS if c in table.columns]
    return table.with_columns(pl.col(c).cast(pl.String).str.slice(3).cast(pl.Int32).alias(c) for c in present)


def to_pandas(table: pl.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = spec_codes(table).select(columns).to_pandas()
    for c in SPEC_COLUMNS:
        if c in frame:
            frame[c] = pd.Categorical(frame[c], categories=range(64))
    return frame


def _signed_log(x: Floats) -> Floats:
    """Rates span orders of magnitude; a signed log keeps their order and tames the tails for a linear model."""
    return np.asarray(np.sign(x) * np.log1p(np.abs(x)), dtype=np.float64)


class CoxModel:
    name = "cox"

    def __init__(self, alpha: float = 1.0) -> None:
        self.model = CoxPHSurvivalAnalysis(alpha=alpha, ties="breslow", n_iter=200)
        self.scaler = StandardScaler()
        self.columns: list[str] = []

    def _matrix(self, table: pl.DataFrame, fit: bool) -> Floats:
        numeric = _signed_log(table.select(self.columns).to_numpy().astype(np.float64))
        specs = spec_codes(table).select(SPEC_COLUMNS).to_numpy()
        onehot = np.column_stack([(specs[:, i : i + 1] == np.arange(8)).astype(np.float64) for i in range(8)])
        x = np.column_stack([numeric, onehot])
        return np.asarray(self.scaler.fit_transform(x) if fit else self.scaler.transform(x), dtype=np.float64)

    def fit(self, train: pl.DataFrame) -> Self:
        self.columns = numeric_columns(train)
        self.model.fit(self._matrix(train, fit=True), survival_array(train))
        return self

    def survival_at(self, table: pl.DataFrame) -> Floats:
        curves = self.model.predict_survival_function(self._matrix(table, fit=False), return_array=True)
        times = self.model.unique_times_
        idx = [max(int(np.searchsorted(times, h, side="right")) - 1, 0) for h in HORIZONS]
        return np.asarray(curves[:, idx], dtype=np.float64)

    def window_probs(self, table: pl.DataFrame) -> Floats:
        return window_probs(self.survival_at(table))


class AftModel:
    name = "xgboost_aft"

    def __init__(self, rounds: int = 600, sigma: float = 1.2) -> None:
        self.rounds = rounds
        self.sigma = sigma
        self.params = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": sigma,
            "tree_method": "hist",
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": SEED,
        }
        self.booster: xgb.Booster | None = None
        self.columns: list[str] = []

    def _dmatrix(self, table: pl.DataFrame, with_labels: bool) -> xgb.DMatrix:
        data = xgb.DMatrix(to_pandas(table, self.columns), enable_categorical=True)
        if with_labels:
            d = np.maximum(table["duration"].to_numpy(), MIN_TIME)
            event = table["event"].to_numpy().astype(bool)
            data.set_float_info("label_lower_bound", d)
            data.set_float_info("label_upper_bound", np.where(event, d, np.inf))
        return data

    def fit(self, train: pl.DataFrame) -> Self:
        self.columns = feature_columns(train)
        self.booster = xgb.train(self.params, self._dmatrix(train, with_labels=True), num_boost_round=self.rounds)
        return self

    def survival_at(self, table: pl.DataFrame) -> Floats:
        assert self.booster is not None, "fit first"
        mu = self.booster.predict(self._dmatrix(table, with_labels=False), output_margin=True)
        z = (np.log(np.array(HORIZONS))[None, :] - mu[:, None]) / self.sigma
        return np.asarray(norm.sf(z), dtype=np.float64)

    def window_probs(self, table: pl.DataFrame) -> Floats:
        return window_probs(self.survival_at(table))


INTERVALS = ((0.0, 6.0), (6.0, 12.0), (12.0, 24.0), (24.0, 48.0))

LGB_PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": SEED,
    "verbose": -1,
}


def person_period(table: pl.DataFrame) -> pl.DataFrame:
    """
    One row per cut point and window it was at risk in, the standard discrete-time survival layout.
    `fails` is 1 only in the window the repair fell into. A truck censored part-way through a window is left out
    of that window, since whether it would have failed there is unknown.
    """
    parts = []
    for j, (lo, hi) in enumerate(INTERVALS):
        d, e = pl.col("duration"), pl.col("event")
        survived = d > hi
        failed_here = (e == 1) & (d > lo) & (d <= hi)
        parts.append(
            table.filter(survived | failed_here).with_columns(
                pl.lit(j, dtype=pl.Int32).alias("interval"),
                failed_here.cast(pl.Int8).alias("fails"),
            )
        )
    return pl.concat(parts)


class HazardModel:
    name = "lightgbm_hazard"

    def __init__(self, rounds: int = 500) -> None:
        self.rounds = rounds
        self.booster: lgb.Booster | None = None
        self.columns: list[str] = []

    def fit(self, train: pl.DataFrame) -> Self:
        self.columns = [*feature_columns(train), "interval"]
        rows = person_period(train)
        data = lgb.Dataset(to_pandas(rows, self.columns), label=rows["fails"].to_numpy(), free_raw_data=True)
        self.booster = lgb.train({**LGB_PARAMS, "objective": "binary"}, data, num_boost_round=self.rounds)
        return self

    def hazards(self, table: pl.DataFrame) -> Floats:
        assert self.booster is not None, "fit first"
        out = np.empty((table.height, len(INTERVALS)))
        # Build the frame once and only change the interval column: conversion dominates for small batches.
        frame = to_pandas(table.with_columns(pl.lit(0, dtype=pl.Int32).alias("interval")), self.columns)
        for j in range(len(INTERVALS)):
            frame["interval"] = np.int32(j)
            out[:, j] = np.asarray(self.booster.predict(frame), dtype=np.float64)
        return out

    def survival_at(self, table: pl.DataFrame) -> Floats:
        return np.asarray(np.cumprod(1.0 - self.hazards(table), axis=1), dtype=np.float64)

    def window_probs(self, table: pl.DataFrame) -> Floats:
        return window_probs(self.survival_at(table))


class WindowClassifier:
    name = "lightgbm_window_classifier"

    def __init__(self, rounds: int = 500) -> None:
        self.rounds = rounds
        self.booster: lgb.Booster | None = None
        self.columns: list[str] = []

    def fit(self, train: pl.DataFrame) -> Self:
        known = train.filter(pl.col("window_class").is_not_null())
        self.columns = feature_columns(known)
        data = lgb.Dataset(to_pandas(known, self.columns), label=known["window_class"].to_numpy())
        params = {**LGB_PARAMS, "objective": "multiclass", "num_class": N_CLASSES}
        self.booster = lgb.train(params, data, num_boost_round=self.rounds)
        return self

    def window_probs(self, table: pl.DataFrame) -> Floats:
        assert self.booster is not None, "fit first"
        return np.asarray(self.booster.predict(to_pandas(table, self.columns)), dtype=np.float64)


def all_models() -> list[WindowModel]:
    return [CoxModel(), AftModel(), HazardModel(), WindowClassifier()]
