"""
The modelling tables, built from the validated Parquet files:

- train: random cut points per vehicle, each with its remaining time, event flag and warning window
- validation and test: each vehicle at its last readout, with SCANIA's warning-window label
"""

from pathlib import Path

import polars as pl

from predmaint.features.build import (
    at_last_readout,
    readout_features,
    sample_landmarks,
    survival_targets,
    window_class,
    with_specifications,
)

LANDMARKS_PER_VEHICLE = 5
SEED = 42


def train_table(processed: Path) -> pl.DataFrame:
    features = readout_features(pl.scan_parquet(processed / "train_readouts.parquet"))
    landmarks = sample_landmarks(features, LANDMARKS_PER_VEHICLE, SEED)
    table = survival_targets(landmarks, pl.scan_parquet(processed / "train_targets.parquet"))
    table = table.with_columns(window_class(pl.col("duration"), pl.col("event")))
    return with_specifications(table, pl.scan_parquet(processed / "train_specifications.parquet")).collect()


def holdout_table(processed: Path, split: str) -> pl.DataFrame:
    features = at_last_readout(readout_features(pl.scan_parquet(processed / f"{split}_readouts.parquet")))
    table = features.join(pl.scan_parquet(processed / f"{split}_targets.parquet"), on="vehicle_id")
    return with_specifications(table, pl.scan_parquet(processed / f"{split}_specifications.parquet")).collect()


def build_all(processed: Path, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"train": train_table(processed)} | {s: holdout_table(processed, s) for s in ("validation", "test")}
    for name, table in tables.items():
        table.write_parquet(out_dir / f"{name}_features.parquet", compression="zstd")
    return {name: table.height for name, table in tables.items()}
