"""
Data contracts. Every raw table is checked before anything downstream reads it, so a changed or corrupt
file fails loudly here instead of quietly skewing a model.
"""

import pandera.polars as pa
import polars as pl

from predmaint.data.schema import N_CLASSES, SENSOR_COLUMNS, SPEC_COLUMNS

_sensor = {c: pa.Column(pl.Float64, nullable=True, checks=pa.Check.ge(0)) for c in SENSOR_COLUMNS}

readouts = pa.DataFrameSchema(
    {
        "vehicle_id": pa.Column(pl.Int64, checks=pa.Check.ge(0)),
        "time_step": pa.Column(pl.Float64, checks=pa.Check.ge(0)),
        **_sensor,
    },
    unique=["vehicle_id", "time_step"],
    strict=True,
    name="operational_readouts",
)

specifications = pa.DataFrameSchema(
    {
        "vehicle_id": pa.Column(pl.Int64, unique=True, checks=pa.Check.ge(0)),
        **{c: pa.Column(pl.String, checks=pa.Check.str_matches(r"^Cat\d+$")) for c in SPEC_COLUMNS},
    },
    strict=True,
    name="specifications",
)

time_to_event = pa.DataFrameSchema(
    {
        "vehicle_id": pa.Column(pl.Int64, unique=True, checks=pa.Check.ge(0)),
        "length_of_study_time_step": pa.Column(pl.Float64, checks=pa.Check.gt(0)),
        "in_study_repair": pa.Column(pl.Int64, checks=pa.Check.isin([0, 1])),
    },
    strict=True,
    name="time_to_event",
)

labels = pa.DataFrameSchema(
    {
        "vehicle_id": pa.Column(pl.Int64, unique=True, checks=pa.Check.ge(0)),
        "class_label": pa.Column(pl.Int64, checks=pa.Check.isin(list(range(N_CLASSES)))),
    },
    strict=True,
    name="labels",
)
