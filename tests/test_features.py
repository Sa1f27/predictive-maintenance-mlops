import polars as pl
import pytest
from polars.testing import assert_frame_equal

from predmaint.features.build import (
    at_last_readout,
    readout_features,
    sample_landmarks,
    survival_targets,
    window_class,
)


def test_lifetime_and_recent_rates(readouts: pl.DataFrame) -> None:
    f = readout_features(readouts.lazy()).collect()
    last = at_last_readout(f.lazy()).collect().sort("vehicle_id")
    v1, v2 = last.row(0, named=True), last.row(1, named=True)
    # Vehicle 1: steady 10 per step, so recent equals lifetime and acceleration is 1.
    assert v1["c171_rate"] == pytest.approx(10.0)
    assert v1["c171_rate_recent"] == pytest.approx(10.0)
    assert v1["c171_accel"] == pytest.approx(1.0)
    # Vehicle 2: 200 after 10 steps overall (20 per step), but 30 per step over the last 5, so it is speeding up.
    assert v2["c171_rate"] == pytest.approx(20.0)
    assert v2["c171_rate_recent"] == pytest.approx(30.0)
    assert v2["c171_accel"] == pytest.approx(1.5)


def test_features_use_only_the_past(readouts: pl.DataFrame) -> None:
    """Features at a readout must not change when later readouts are added."""
    full = readout_features(readouts.lazy()).collect().filter((pl.col("vehicle_id") == 2) & (pl.col("time_step") == 6))
    cut = readouts.filter(pl.col("time_step") <= 6)
    partial = readout_features(cut.lazy()).collect().filter((pl.col("vehicle_id") == 2) & (pl.col("time_step") == 6))
    # Equal up to floating-point summation order.
    assert_frame_equal(full, partial, rel_tol=1e-12)


def test_uniform_histogram_has_centred_mean(readouts: pl.DataFrame) -> None:
    f = readout_features(readouts.lazy()).collect()
    # Every bin holds the same count, so the load sits in the middle and the shift is zero.
    assert f["h167_life_mean"].to_list() == pytest.approx([0.5] * f.height)
    assert f.filter(pl.col("n_readouts") > 5)["h167_mean_shift"].to_list() == pytest.approx([0.0] * 10)


def test_gaps_are_filled_with_the_last_known_value(readouts: pl.DataFrame) -> None:
    gappy = readouts.with_columns(
        pl.when((pl.col("vehicle_id") == 1) & (pl.col("time_step") == 4))
        .then(None)
        .otherwise(pl.col("171_0"))
        .alias("171_0")
    )
    f = readout_features(gappy.lazy()).collect().filter((pl.col("vehicle_id") == 1) & (pl.col("time_step") == 4))
    assert f["c171_rate"].item() == pytest.approx(30.0 / 4.0)


def test_landmarks_are_seeded_and_capped(readouts: pl.DataFrame) -> None:
    f = readout_features(readouts.lazy())
    a = sample_landmarks(f, per_vehicle=3, seed=7).collect().sort("vehicle_id", "time_step")
    b = sample_landmarks(f, per_vehicle=3, seed=7).collect().sort("vehicle_id", "time_step")
    assert a.equals(b)
    assert a.group_by("vehicle_id").len()["len"].to_list() == [3, 3]


def test_survival_targets() -> None:
    landmarks = pl.LazyFrame({"vehicle_id": [1, 1], "time_step": [10.0, 30.0]})
    tte = pl.LazyFrame({"vehicle_id": [1], "length_of_study_time_step": [40.0], "in_study_repair": [1]})
    out = survival_targets(landmarks, tte).collect().sort("time_step")
    assert out["duration"].to_list() == [30.0, 10.0]
    assert out["event"].to_list() == [1, 1]


@pytest.mark.parametrize(
    ("duration", "event", "expected"),
    [
        (100.0, 0, 0),  # censored but far from the end: healthy is known
        (100.0, 1, 0),
        (30.0, 1, 1),
        (20.0, 1, 2),
        (8.0, 1, 3),
        (3.0, 1, 4),
        (30.0, 0, None),  # censored within 48 steps: could have failed right after, so unknown
    ],
)
def test_window_class(duration: float, event: int, expected: int | None) -> None:
    out = pl.DataFrame({"d": [duration], "e": [event]}).select(window_class(pl.col("d"), pl.col("e")))
    assert out.item() == expected
