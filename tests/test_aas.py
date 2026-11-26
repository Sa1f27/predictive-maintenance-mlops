import asyncio
import base64
import json

import httpx
import pytest

from predmaint.serving.predictor import Driver, Score
from predmaint.twin import aas

SCORE = Score(
    vehicle_id=7,
    time_step=120.5,
    window_probs=[0.6, 0.2, 0.1, 0.06, 0.04],
    alert_window=2,
    window_set=[0, 1, 2],
    risk_48=0.4,
    drivers=[Driver("age", 120.5, 0.8), Driver("Spec_1", None, -0.2)] + [Driver(f"f{i}", 1.0, 0.01) for i in range(9)],
)


def _elements(submodel: dict[str, object]) -> dict[str, dict[str, object]]:
    return {e["idShort"]: e for e in submodel["submodelElements"]}  # type: ignore[attr-defined,index]


def test_identifiers_are_base64url_without_padding() -> None:
    encoded = aas.encode(aas.shell_id(7))
    assert "=" not in encoded and "/" not in encoded and "+" not in encoded
    assert base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode() == "urn:predmaint:aas:truck-7"


def test_shell_references_both_submodels() -> None:
    shell = aas.shell(7)
    refs = [r["keys"][0]["value"] for r in shell["submodels"]]
    assert refs == [aas.submodel_id(7, "Specification"), aas.submodel_id(7, "Health")]
    assert shell["assetInformation"] == {"assetKind": "Instance", "globalAssetId": "urn:predmaint:asset:truck-7"}


def test_health_carries_the_assessment() -> None:
    elements = _elements(aas.health(SCORE, "3"))
    assert elements["AlertWindow"]["value"] == "12 to 24"
    assert elements["WarningWindowSet"]["value"] == "beyond 48, 24 to 48, 12 to 24"
    assert float(elements["RiskWithin48Steps"]["value"]) == pytest.approx(0.4)  # type: ignore[arg-type]
    probs = elements["WindowProbabilities"]["value"]
    assert [float(p["value"]) for p in probs] == SCORE.window_probs  # type: ignore[attr-defined,index]
    assert all("idShort" not in p for p in probs)  # type: ignore[attr-defined]


def test_health_keeps_top_drivers_and_omits_missing_values() -> None:
    drivers = _elements(aas.health(SCORE, "3"))["Drivers"]["value"]
    assert len(drivers) == aas.TOP_DRIVERS  # type: ignore[arg-type]
    categorical = {e["idShort"]: e for e in drivers[1]["value"]}  # type: ignore[index]
    assert categorical["Feature"]["value"] == "Spec_1"
    assert "value" not in categorical["Value"]


class _Repository:
    """An in-memory AAS repository: PUT on a missing element is 404, POST creates it; can be told to fail."""

    def __init__(self) -> None:
        self.items: dict[str, dict[str, object]] = {}
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            return httpx.Response(503)
        parts = request.url.path.strip("/").split("/")
        if request.method == "POST":
            body = json.loads(request.content)
            self.items[body["id"]] = body
            return httpx.Response(201, json=body)
        key = base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)).decode()
        if key not in self.items:
            return httpx.Response(404)
        self.items[key] = json.loads(request.content)
        return httpx.Response(204)


async def _specs(ids: list[int]) -> dict[int, dict[str, str]]:
    return {i: {"Spec_0": "Cat0"} for i in ids}


def test_publisher_registers_once_keeps_latest_and_retries() -> None:
    asyncio.run(_publisher_scenario())


async def _publisher_scenario() -> None:
    repo = _Repository()
    twin = aas.TwinPublisher("http://aas", _specs)
    async with httpx.AsyncClient(base_url="http://aas", transport=httpx.MockTransport(repo)) as client:
        repo.down = True
        await twin.on_score(SCORE, "1")
        await twin.flush(client)
        assert twin.failures and not repo.items

        repo.down = False
        newer = Score(**{**SCORE.__dict__, "time_step": 130.0})
        await twin.on_score(newer, "1")
        await twin.flush(client)
        health = repo.items[aas.submodel_id(7, "Health")]
        assert float(_elements(health)["TimeStep"]["value"]) == 130.0  # type: ignore[arg-type]
        assert aas.shell_id(7) in repo.items and twin.pushed == 1

        await twin.flush(client)  # nothing new: no requests, no change
        assert twin.pushed == 1
