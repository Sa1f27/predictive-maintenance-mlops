"""
Batch scoring from uploaded files in SCANIA's own published format: an operational readouts CSV (vehicle_id,
time_step and the 105 sensor columns) and a specifications CSV (vehicle_id and Spec_0 to Spec_7). Each truck is
scored at its last readout, exactly like the validation and test sets. Nothing is stored.
"""

import io

import polars as pl

from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS

MAX_BYTES = 25 * 1024 * 1024
MAX_VEHICLES = 2_000


class UploadError(ValueError):
    """A problem with the uploaded files, worded for the person who uploaded them."""


def _read(raw: bytes, label: str) -> pl.DataFrame:
    if not raw:
        raise UploadError(f"the {label} file is empty")
    if len(raw) > MAX_BYTES:
        raise UploadError(f"the {label} file is larger than {MAX_BYTES // (1024 * 1024)} MB")
    try:
        return pl.read_csv(io.BytesIO(raw), infer_schema_length=0)  # everything as text first, cast below
    except Exception as exc:
        raise UploadError(f"the {label} file is not a readable CSV: {exc}") from exc


def _require(table: pl.DataFrame, columns: list[str], label: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        shown = ", ".join(missing[:6]) + (f" and {len(missing) - 6} more" if len(missing) > 6 else "")
        raise UploadError(f"the {label} file is missing columns: {shown}")


def parse(readouts_csv: bytes, specifications_csv: bytes) -> tuple[pl.DataFrame, pl.DataFrame]:
    readouts = _read(readouts_csv, "readouts")
    specs = _read(specifications_csv, "specifications")
    _require(readouts, ["vehicle_id", "time_step", *SENSOR_COLUMNS], "readouts")
    _require(specs, ["vehicle_id", *SPEC_COLUMNS], "specifications")
    try:
        readouts = readouts.select(
            pl.col("vehicle_id").cast(pl.Int64),
            pl.col("time_step").cast(pl.Float64),
            *(pl.col(c).replace("", None).cast(pl.Float64) for c in SENSOR_COLUMNS),
        )
        specs = specs.select(pl.col("vehicle_id").cast(pl.Int64), *(pl.col(c).cast(pl.String) for c in SPEC_COLUMNS))
    except pl.exceptions.InvalidOperationError as exc:
        raise UploadError(f"a value could not be read as a number: {str(exc).splitlines()[0]}") from exc
    if readouts.height == 0:
        raise UploadError("the readouts file has no rows")
    vehicles = set(readouts["vehicle_id"].unique().to_list())
    if len(vehicles) > MAX_VEHICLES:
        raise UploadError(f"{len(vehicles)} trucks uploaded; at most {MAX_VEHICLES} per file")
    without = vehicles - set(specs["vehicle_id"].to_list())
    if without:
        raise UploadError(f"{len(without)} trucks have readouts but no specification, for example {min(without)}")
    return readouts, specs.filter(pl.col("vehicle_id").is_in(list(vehicles))).unique("vehicle_id")
