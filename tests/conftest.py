import polars as pl
import pytest

from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS


def make_readouts(rows: list[tuple[int, float, float]]) -> pl.DataFrame:
    """Readouts where every sensor column holds the same value: enough to check rates and shapes exactly."""
    return pl.DataFrame(
        {
            "vehicle_id": [r[0] for r in rows],
            "time_step": [r[1] for r in rows],
            **{c: [r[2] for r in rows] for c in SENSOR_COLUMNS},
        },
        schema_overrides={"vehicle_id": pl.Int64},
    )


@pytest.fixture
def readouts() -> pl.DataFrame:
    # Vehicle 1 grows at 10 per time step; vehicle 2 at 10 then 30 (it speeds up).
    v1 = [(1, float(t), 10.0 * t) for t in range(1, 11)]
    v2 = [(2, float(t), 10.0 * t if t <= 5 else 50.0 + 30.0 * (t - 5)) for t in range(1, 11)]
    return make_readouts(v1 + v2)


@pytest.fixture
def specs() -> pl.DataFrame:
    return pl.DataFrame({"vehicle_id": [1, 2], **{c: ["Cat0", "Cat1"] for c in SPEC_COLUMNS}})
