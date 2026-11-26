"""
Why an alert fired: exact TreeSHAP contributions from LightGBM itself (`pred_contrib=True`), no extra library.
Explained quantity: the hazard of failing within the next 6 time steps, in log-odds, so contributions add up.
"""

import numpy as np
import numpy.typing as npt
import polars as pl

from predmaint.models.survival import HazardModel, to_pandas

Floats = npt.NDArray[np.float64]


def contributions(model: HazardModel, table: pl.DataFrame) -> tuple[list[str], Floats]:
    """Per vehicle and feature, the push on imminent-failure log-odds. Returns (feature names, matrix)."""
    assert model.booster is not None, "fit first"
    frame = to_pandas(table.with_columns(pl.lit(0, dtype=pl.Int32).alias("interval")), model.columns)
    contrib = np.asarray(model.booster.predict(frame, pred_contrib=True), dtype=np.float64)
    names = [c for c in model.columns if c != "interval"]
    keep = [i for i, c in enumerate(model.columns) if c != "interval"]
    return names, contrib[:, keep]


def global_importance(names: list[str], contrib: Floats) -> pl.DataFrame:
    """Mean absolute contribution per feature: what the model leans on across the fleet."""
    return pl.DataFrame({"feature": names, "mean_abs_shap": np.abs(contrib).mean(axis=0)}).sort(
        "mean_abs_shap", descending=True
    )
