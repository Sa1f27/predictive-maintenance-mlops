"""
Features "as of" every readout, using only that vehicle's past.

All 105 sensor columns are cumulative lifetime counters (checked on the data: none ever decreases), so raw values
mostly measure age. The signal is in how fast they grow and how the shape of each histogram moves:

- counters: lifetime rate, recent rate over the last few readouts, and their ratio (acceleration)
- histograms: lifetime and recent growth of the total, and lifetime versus recent load distribution
  (mean bin, spread, share of the top bins). A shift toward high-load bins is a classic wear signal.

Each readout row becomes one feature row, so a vehicle cut at any readout (as the validation and test sets are)
gets exactly the features it would have had at that moment.
"""

import polars as pl

from predmaint.data.schema import COUNTER_COLUMNS, HISTOGRAM_COLUMNS, SENSOR_COLUMNS, SPEC_COLUMNS, WINDOW_EDGES

RECENT = 5  # readouts in the "recent" window, about 10 time steps at the typical sampling rate
TOP_SHARE = 0.2  # the top 20% of bins count as "high load"
EPS = 1e-9

ID = "vehicle_id"
T = "time_step"


def _rate(now: pl.Expr, then: pl.Expr, t_now: pl.Expr, t_then: pl.Expr) -> pl.Expr:
    return (now - then) / (t_now - t_then).clip(lower_bound=EPS)


def _distribution(bins: tuple[str, ...], prefix: str, lag: bool) -> list[pl.Expr]:
    """Mean bin, spread and top-bin share of a histogram, over the lifetime or over the recent window only."""
    counts = [(pl.col(b) - pl.col(b).shift(RECENT).over(ID)).clip(lower_bound=0) if lag else pl.col(b) for b in bins]
    total = pl.sum_horizontal(counts) + EPS
    n = len(bins)
    mean = pl.sum_horizontal([c * i for i, c in enumerate(counts)]) / total
    second = pl.sum_horizontal([c * i * i for i, c in enumerate(counts)]) / total
    top_from = n - max(1, round(n * TOP_SHARE))
    top = pl.sum_horizontal(counts[top_from:]) / total
    # Normalised to [0, 1] by the bin count so histograms of different sizes are comparable.
    return [
        (mean / (n - 1)).alias(f"{prefix}_mean"),
        ((second - mean * mean).clip(lower_bound=0).sqrt() / (n - 1)).alias(f"{prefix}_spread"),
        top.alias(f"{prefix}_top_share"),
    ]


def readout_features(readouts: pl.LazyFrame) -> pl.LazyFrame:
    """One row per readout with the vehicle's features as of that readout."""
    filled = readouts.sort(ID, T).with_columns(
        # Gaps are rare (about 3% of rows); a cumulative counter's last known value is the honest fill.
        pl.col(SENSOR_COLUMNS).forward_fill().over(ID).fill_null(0)
    )
    t, t_lag = pl.col(T), pl.col(T).shift(RECENT).over(ID)
    has_lag = t_lag.is_not_null()

    exprs: list[pl.Expr] = [
        pl.col(ID),
        t.alias(T),
        t.alias("age"),
        pl.int_range(1, pl.len() + 1).over(ID).alias("n_readouts"),
    ]
    for col in COUNTER_COLUMNS:
        name = f"c{col.removesuffix('_0')}"
        life = pl.col(col) / t.clip(lower_bound=EPS)
        recent = pl.when(has_lag).then(_rate(pl.col(col), pl.col(col).shift(RECENT).over(ID), t, t_lag)).otherwise(life)
        exprs += [
            life.alias(f"{name}_rate"),
            recent.alias(f"{name}_rate_recent"),
            (recent / (life + EPS)).alias(f"{name}_accel"),
        ]

    for var, bins in HISTOGRAM_COLUMNS.items():
        name = f"h{var}"
        total = pl.sum_horizontal(pl.col(bins))
        total_lag = pl.sum_horizontal([pl.col(b).shift(RECENT).over(ID) for b in bins])
        life_rate = total / t.clip(lower_bound=EPS)
        recent_rate = pl.when(has_lag).then(_rate(total, total_lag, t, t_lag)).otherwise(life_rate)
        exprs += [
            life_rate.alias(f"{name}_rate"),
            recent_rate.alias(f"{name}_rate_recent"),
            (recent_rate / (life_rate + EPS)).alias(f"{name}_accel"),
        ]
        exprs += _distribution(bins, f"{name}_life", lag=False)
        exprs += _distribution(bins, f"{name}_recent", lag=True)

    out = filled.select(exprs)
    # Load shift: how far the recent load sits above the lifetime pattern.
    shifts = [
        (pl.col(f"h{v}_recent_mean") - pl.col(f"h{v}_life_mean")).alias(f"h{v}_mean_shift") for v in HISTOGRAM_COLUMNS
    ]
    return out.with_columns(shifts)


def at_last_readout(features: pl.LazyFrame) -> pl.LazyFrame:
    """Validation and test vehicles are cut at their last readout: that is the moment to predict at."""
    return features.sort(ID, T).group_by(ID, maintain_order=True).last()


def sample_landmarks(features: pl.LazyFrame, per_vehicle: int, seed: int) -> pl.LazyFrame:
    """
    Random cut points per training vehicle, mirroring how the test set was built (each vehicle cut at a random
    readout). Seeded, so the same training set comes out every run.
    """
    return features.filter(pl.int_range(pl.len()).shuffle(seed=seed).over(ID) < per_vehicle)


def survival_targets(landmarks: pl.LazyFrame, tte: pl.LazyFrame) -> pl.LazyFrame:
    """Remaining time from each cut point to the repair (event) or the end of observation (censored)."""
    return (
        landmarks.join(tte, on=ID)
        .with_columns(
            (pl.col("length_of_study_time_step") - pl.col(T)).alias("duration"),
            pl.col("in_study_repair").cast(pl.Int8).alias("event"),
        )
        .drop("length_of_study_time_step", "in_study_repair")
    )


def window_class(duration: pl.Expr, event: pl.Expr) -> pl.Expr:
    """
    The five warning windows of the test labels: 0 means more than 48 time steps to failure, 4 means 6 or fewer.
    A vehicle still running when observation ended, less than 48 steps after the cut point, has an unknown class:
    it may have failed right after. Those rows get null rather than a wrong "healthy" label.
    """
    first, second, third, fourth = WINDOW_EDGES
    known = (event == 1) | (duration > first)
    cls = (
        pl.when(duration > first)
        .then(0)
        .when(duration > second)
        .then(1)
        .when(duration > third)
        .then(2)
        .when(duration > fourth)
        .then(3)
        .otherwise(4)
    )
    return pl.when(known).then(cls).otherwise(None).cast(pl.Int8).alias("window_class")


def with_specifications(features: pl.LazyFrame, specs: pl.LazyFrame) -> pl.LazyFrame:
    return features.join(specs.with_columns(pl.col(SPEC_COLUMNS).cast(pl.Categorical)), on=ID, how="left")
