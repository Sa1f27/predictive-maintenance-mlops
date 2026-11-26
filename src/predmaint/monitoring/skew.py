"""
Training against serving skew, measured before any live data: how far SCANIA's validation and test trucks sit from
the training reference the drift monitor uses, feature by feature and on the model's output.

This is the baseline every live drift reading has to be read against. On Component X it is large: several histogram
rates are distributed very differently in the three published splits, so a monitor fed with test trucks reports
drift from its first minute, correctly.
"""

from pathlib import Path

import numpy as np
import polars as pl

from predmaint.monitoring.drift import PREDICTION, Profile, psi
from predmaint.serving.predictor import Predictor

SPLITS = ("validation", "test")


def split_skew(predictor: Predictor, features_dir: Path) -> pl.DataFrame:
    if predictor.reference is None:
        raise ValueError("the bundle has no drift reference; export it again")
    profiles = [Profile(**p) for p in predictor.reference["profiles"]]
    columns: dict[str, list[float]] = {}
    for split in SPLITS:
        table = pl.read_parquet(features_dir / f"{split}_features.parquet")
        risk = 1.0 - predictor.model.window_probs(table)[:, 0]
        columns[f"psi_{split}"] = [
            psi(
                np.asarray(p.shares),
                p.counts(risk if p.name == PREDICTION else table[p.name].cast(pl.Float64).to_numpy()),
            )
            for p in profiles
        ]
    return pl.DataFrame({"variable": [p.name for p in profiles], **columns}).sort("psi_test", descending=True)
