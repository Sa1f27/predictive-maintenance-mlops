import numpy as np
import polars as pl
import pytest

from predmaint.monitoring import drift
from predmaint.monitoring.report import render

RNG = np.random.default_rng(0)


def _reference(n: int = 5_000) -> tuple[pl.DataFrame, dict[str, object]]:
    table = pl.DataFrame(
        {
            "rate": RNG.lognormal(0, 1, n),
            "mostly_zero": np.where(RNG.random(n) < 0.7, 0.0, RNG.exponential(1, n)),
            "sometimes_missing": np.where(RNG.random(n) < 0.1, np.nan, RNG.normal(0, 1, n)),
        }
    )
    risk = RNG.beta(2, 5, n)
    return table, drift.build_reference(table, list(table.columns), risk)


def test_psi_is_zero_for_identical_shares_and_grows_with_shift() -> None:
    shares = np.full(10, 0.1)
    assert drift.psi(shares, shares * 1000) == pytest.approx(0.0, abs=1e-12)
    shifted = np.array([0.0, 0, 0, 0, 0, 0.1, 0.1, 0.2, 0.3, 0.3]) * 1000
    assert drift.psi(shares, shifted) > drift.SIGNIFICANT


def test_profile_handles_ties_and_missing_values() -> None:
    _, reference = _reference()
    profiles = {p["name"]: p for p in reference["profiles"]}  # type: ignore[attr-defined]
    zero = profiles["mostly_zero"]
    assert len(zero["edges"]) < drift.BINS - 1  # repeated deciles collapse
    assert sum(zero["shares"]) == pytest.approx(1.0)
    assert profiles["sometimes_missing"]["shares"][-1] == pytest.approx(0.1, abs=0.02)


def test_same_population_is_stable_and_a_recalibration_is_drift() -> None:
    table, reference = _reference()
    same = drift.DriftMonitor(reference)
    same.observe(table.head(1_500), list(RNG.beta(2, 5, 1_500)))
    assert same.status().status == "stable"

    def rate_psi(factor: float) -> drift.DriftStatus:
        monitor = drift.DriftMonitor(reference)
        monitor.observe(table.head(1_500).with_columns(pl.col("rate") * factor), list(RNG.beta(2, 5, 1_500)))
        return monitor.status()

    assert drift.level(dict(rate_psi(1.5).features)["rate"]) == "moderate"  # small against a log-sd of 1
    doubled = rate_psi(2.0)  # one of three features recalibrated: 33% of features, above the drift share
    assert doubled.status == "drift" and doubled.features[0][0] == "rate"


def test_one_shifted_feature_among_many_is_a_feature_shift_not_drift() -> None:
    n = 5_000
    table = pl.DataFrame({f"f{i}": RNG.lognormal(0, 1, n) for i in range(10)})
    risk = RNG.beta(2, 5, n)
    monitor = drift.DriftMonitor(drift.build_reference(table, list(table.columns), risk))
    monitor.observe(table.head(1_500).with_columns(pl.col("f3") * 3), list(risk[:1_500]))
    status = monitor.status()
    assert status.status == "feature shift" and status.features[0][0] == "f3"


def test_output_drift_alone_is_drift() -> None:
    table, reference = _reference()
    monitor = drift.DriftMonitor(reference)
    monitor.observe(table.head(1_000), list(RNG.beta(5, 2, 1_000)))  # the model suddenly sees far more risk
    status = monitor.status()
    assert status.drift_share == 0.0 and status.status == "drift"


def test_too_few_rows_is_not_a_verdict_and_missing_columns_count_as_missing() -> None:
    table, reference = _reference()
    monitor = drift.DriftMonitor(reference)
    monitor.observe(table.head(50).drop("rate"), [0.2] * 50)
    status = monitor.status()
    assert status.status == "insufficient data"
    assert dict(status.features)["rate"] > drift.SIGNIFICANT


def test_report_renders_every_variable() -> None:
    table, reference = _reference()
    monitor = drift.DriftMonitor(reference)
    monitor.observe(table.head(600), list(RNG.beta(2, 5, 600)))
    html = render(monitor, "7")
    assert html.startswith("<!doctype html>") and "Model version 7" in html
    for name in ("rate", "mostly_zero", "sometimes_missing", "risk within 48 steps"):
        assert name in html
