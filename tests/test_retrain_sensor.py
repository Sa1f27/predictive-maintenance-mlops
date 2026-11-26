from datetime import UTC, datetime, timedelta
from typing import Any

import dagster as dg
import httpx
import pytest

from predmaint.pipeline import definitions


class _Response:
    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body

    def json(self) -> dict[str, Any]:
        return self.body


def _verdict(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    body = {"status": status, "drift_share": 0.3, "top_features": [{"feature": "h397_rate", "psi": 3.0}]}
    monkeypatch.setattr(definitions.httpx, "get", lambda *a, **k: _Response(body))


def test_drift_starts_a_retrain_and_moves_the_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    _verdict(monkeypatch, "drift")
    result = definitions.drift_sensor(dg.build_sensor_context())
    assert isinstance(result, dg.SensorResult)
    assert result.run_requests and result.run_requests[0].tags["trigger"] == "drift"
    assert result.cursor is not None


def test_a_feature_shift_never_retrains(monkeypatch: pytest.MonkeyPatch) -> None:
    _verdict(monkeypatch, "feature shift")
    result = definitions.drift_sensor(dg.build_sensor_context())
    assert isinstance(result, dg.SkipReason) and "sensors and data" in (result.skip_message or "")


def test_persistent_drift_retrains_at_most_once_a_day(monkeypatch: pytest.MonkeyPatch) -> None:
    _verdict(monkeypatch, "drift")
    recent = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    assert isinstance(definitions.drift_sensor(dg.build_sensor_context(cursor=recent)), dg.SkipReason)
    old = (datetime.now(UTC) - timedelta(hours=30)).isoformat()
    assert isinstance(definitions.drift_sensor(dg.build_sensor_context(cursor=old)), dg.SensorResult)


def test_an_unreachable_platform_is_a_skip_not_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*args: object, **kwargs: object) -> None:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(definitions.httpx, "get", down)
    assert isinstance(definitions.drift_sensor(dg.build_sensor_context()), dg.SkipReason)
