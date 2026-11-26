"""
Raw CSV to validated Parquet. Each table is read with an explicit schema, checked against its contract,
cross-checked against the other tables of its split, sorted and written as zstd Parquet.
"""

from collections.abc import Mapping
from pathlib import Path

import polars as pl

from predmaint.data import contracts
from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS

READOUT_DTYPES = {"vehicle_id": pl.Int64, "time_step": pl.Float64, **dict.fromkeys(SENSOR_COLUMNS, pl.Float64)}
SPEC_DTYPES = {"vehicle_id": pl.Int64, **dict.fromkeys(SPEC_COLUMNS, pl.String)}
TTE_DTYPES = {"vehicle_id": pl.Int64, "length_of_study_time_step": pl.Float64, "in_study_repair": pl.Int64}
LABEL_DTYPES = {"vehicle_id": pl.Int64, "class_label": pl.Int64}

SPLIT_FILES = {
    "train": ("train_operational_readouts.csv", "train_specifications.csv", "train_tte.csv"),
    "validation": ("validation_operational_readouts.csv", "validation_specifications.csv", "validation_labels.csv"),
    "test": ("test_operational_readouts.csv", "test_specifications.csv", "test_labels.csv"),
}


def _read(path: Path, dtypes: Mapping[str, pl.DataType | type[pl.DataType]]) -> pl.DataFrame:
    return pl.read_csv(path, schema_overrides=dtypes, infer_schema=False)


def check_consistency(readouts: pl.DataFrame, specs: pl.DataFrame, targets: pl.DataFrame, split: str) -> None:
    """Every vehicle must appear in all three tables, and training readouts may not run past the study length."""
    ids = set(readouts["vehicle_id"].unique().to_list())
    for name, table in (("specifications", specs), ("targets", targets)):
        other = set(table["vehicle_id"].to_list())
        if ids != other:
            raise ValueError(f"{split}: readouts and {name} disagree on {len(ids ^ other)} vehicles")
    if "length_of_study_time_step" in targets.columns:
        late = (
            readouts.group_by("vehicle_id")
            .agg(pl.col("time_step").max().alias("last"))
            .join(targets, on="vehicle_id")
            .filter(pl.col("last") > pl.col("length_of_study_time_step"))
        )
        if late.height:
            raise ValueError(f"{split}: {late.height} vehicles have readouts after the end of their study period")


def prepare_split(raw_dir: Path, out_dir: Path, split: str) -> dict[str, int]:
    readout_file, spec_file, target_file = SPLIT_FILES[split]
    readouts = contracts.readouts.validate(_read(raw_dir / readout_file, READOUT_DTYPES))
    specs = contracts.specifications.validate(_read(raw_dir / spec_file, SPEC_DTYPES))
    if split == "train":
        targets = contracts.time_to_event.validate(_read(raw_dir / target_file, TTE_DTYPES))
    else:
        targets = contracts.labels.validate(_read(raw_dir / target_file, LABEL_DTYPES))
    check_consistency(readouts, specs, targets, split)

    out_dir.mkdir(parents=True, exist_ok=True)
    readouts.sort("vehicle_id", "time_step").write_parquet(out_dir / f"{split}_readouts.parquet", compression="zstd")
    specs.sort("vehicle_id").write_parquet(out_dir / f"{split}_specifications.parquet", compression="zstd")
    targets.sort("vehicle_id").write_parquet(out_dir / f"{split}_targets.parquet", compression="zstd")
    return {f"{split}_readouts": readouts.height, f"{split}_vehicles": specs.height}


def prepare_all(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in SPLIT_FILES:
        counts |= prepare_split(raw_dir, out_dir, split)
    return counts
