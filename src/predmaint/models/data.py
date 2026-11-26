"""Loading the feature tables for modelling, and the vehicle-level split used to evaluate survival quality."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from predmaint.data.schema import SPEC_COLUMNS

NOT_FEATURES = frozenset({"vehicle_id", "time_step", "duration", "event", "window_class", "class_label"})
HOLDOUT_SHARE = 0.2
SEED = 42


def feature_columns(table: pl.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in NOT_FEATURES]


def numeric_columns(table: pl.DataFrame) -> list[str]:
    return [c for c in feature_columns(table) if c not in SPEC_COLUMNS]


@dataclass(frozen=True)
class Tables:
    train: pl.DataFrame  # training cut points, with duration, event and window_class
    holdout: pl.DataFrame  # the same, for vehicles kept out of training: survival metrics and calibration
    validation: pl.DataFrame  # SCANIA validation vehicles at their last readout, with class_label
    test: pl.DataFrame  # SCANIA test vehicles, scored once at the end


def load(features_dir: Path) -> Tables:
    train = pl.read_parquet(features_dir / "train_features.parquet")
    vehicles = train["vehicle_id"].unique().sort()
    rng = np.random.default_rng(SEED)
    held = set(rng.choice(vehicles.to_numpy(), size=round(len(vehicles) * HOLDOUT_SHARE), replace=False).tolist())
    in_holdout = pl.col("vehicle_id").is_in(list(held))
    return Tables(
        train=train.filter(~in_holdout),
        holdout=train.filter(in_holdout),
        validation=pl.read_parquet(features_dir / "validation_features.parquet"),
        test=pl.read_parquet(features_dir / "test_features.parquet"),
    )


def survival_array(table: pl.DataFrame) -> npt.NDArray[np.void]:
    """The structured (event, time) array scikit-survival expects."""
    out = np.empty(table.height, dtype=[("event", bool), ("time", np.float64)])
    out["event"] = table["event"].to_numpy().astype(bool)
    out["time"] = table["duration"].to_numpy()
    return out
