import polars as pl
import pytest
from pandera.errors import SchemaError, SchemaErrors

from predmaint.data import contracts
from predmaint.data.prepare import check_consistency


def test_valid_readouts_pass(readouts: pl.DataFrame) -> None:
    contracts.readouts.validate(readouts)


def test_negative_sensor_value_fails(readouts: pl.DataFrame) -> None:
    bad = readouts.with_columns(
        pl.when(pl.int_range(pl.len()) == 3).then(-1.0).otherwise(pl.col("171_0")).alias("171_0")
    )
    with pytest.raises((SchemaError, SchemaErrors)):
        contracts.readouts.validate(bad)


def test_duplicate_readout_fails(readouts: pl.DataFrame) -> None:
    with pytest.raises((SchemaError, SchemaErrors)):
        contracts.readouts.validate(pl.concat([readouts, readouts.head(1)]))


def test_unexpected_column_fails(readouts: pl.DataFrame) -> None:
    with pytest.raises((SchemaError, SchemaErrors)):
        contracts.readouts.validate(readouts.with_columns(pl.lit(1.0).alias("999_0")))


def test_label_outside_the_five_windows_fails() -> None:
    with pytest.raises((SchemaError, SchemaErrors)):
        contracts.labels.validate(pl.DataFrame({"vehicle_id": [1], "class_label": [5]}))


def test_tables_must_cover_the_same_vehicles(readouts: pl.DataFrame, specs: pl.DataFrame) -> None:
    tte = pl.DataFrame({"vehicle_id": [1], "length_of_study_time_step": [20.0], "in_study_repair": [0]})
    with pytest.raises(ValueError, match="disagree"):
        check_consistency(readouts, specs, tte, "train")


def test_readouts_after_the_study_end_fail(readouts: pl.DataFrame, specs: pl.DataFrame) -> None:
    tte = pl.DataFrame({"vehicle_id": [1, 2], "length_of_study_time_step": [20.0, 5.0], "in_study_repair": [0, 1]})
    with pytest.raises(ValueError, match="after the end"):
        check_consistency(readouts, specs, tte, "train")
