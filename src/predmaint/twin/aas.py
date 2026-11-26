"""
Asset Administration Shells for the fleet, in the AAS metamodel v3 JSON form, kept current through the AAS API v3
(Part 2) of any compliant repository. Eclipse BaSyx is the one in compose.yaml.

Each truck gets one shell and two submodels:
    Specification   the eight specification codes, written once when the truck is first seen
    Health          the latest assessment: risk, the cost-optimal alert, the conformal window set and the drivers

There is no released IDTA template for a learned failure forecast, so the submodels carry this project's own
semantic ids rather than borrowing a template's id for a structure it does not define.

The publisher is a platform listener that only records the newest score per truck; a separate loop pushes those to
the repository every couple of seconds. Scoring never waits on the twin, and a truck that is scored ten times
between pushes costs one request, because a twin shows current state, not history (TimescaleDB keeps that).
"""

import asyncio
import base64
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from predmaint.monitoring import metrics
from predmaint.serving.predictor import Score

log = logging.getLogger(__name__)

URN = "urn:predmaint"
SPEC_SEMANTIC_ID = f"{URN}:semantic:truck-specification:1"
HEALTH_SEMANTIC_ID = f"{URN}:semantic:component-x-health:1"

# Warning window labels in class order, in time steps before failure.
WINDOWS = ("beyond 48", "24 to 48", "12 to 24", "6 to 12", "0 to 6")
TOP_DRIVERS = 5

SpecsLookup = Callable[[list[int]], Awaitable[dict[int, dict[str, str]]]]


def shell_id(vehicle_id: int) -> str:
    return f"{URN}:aas:truck-{vehicle_id}"


def asset_id(vehicle_id: int) -> str:
    return f"{URN}:asset:truck-{vehicle_id}"


def submodel_id(vehicle_id: int, name: str) -> str:
    return f"{URN}:submodel:truck-{vehicle_id}:{name.lower()}"


def encode(identifier: str) -> str:
    """Identifiers travel in URL paths base64url encoded, without padding (AAS API v3)."""
    return base64.urlsafe_b64encode(identifier.encode()).decode().rstrip("=")


def _reference(kind: str, value: str) -> dict[str, Any]:
    ref_type = "ModelReference" if kind == "Submodel" else "ExternalReference"
    return {"type": ref_type, "keys": [{"type": kind, "value": value}]}


def _property(id_short: str | None, value: str | float | None, value_type: str = "xs:string") -> dict[str, Any]:
    prop: dict[str, Any] = {"modelType": "Property", "valueType": value_type}
    if id_short is not None:  # elements of a SubmodelElementList carry no idShort
        prop["idShort"] = id_short
    if value is not None:
        prop["value"] = value if isinstance(value, str) else repr(float(value))
    return prop


def _submodel(vehicle_id: int, name: str, semantic_id: str, elements: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "modelType": "Submodel",
        "id": submodel_id(vehicle_id, name),
        "idShort": name,
        "kind": "Instance",
        "semanticId": _reference("GlobalReference", semantic_id),
        "submodelElements": elements,
    }


def shell(vehicle_id: int) -> dict[str, Any]:
    return {
        "modelType": "AssetAdministrationShell",
        "id": shell_id(vehicle_id),
        "idShort": f"Truck_{vehicle_id}",
        "description": [{"language": "en", "text": f"SCANIA truck {vehicle_id}, Component X health"}],
        "assetInformation": {"assetKind": "Instance", "globalAssetId": asset_id(vehicle_id)},
        "submodels": [_reference("Submodel", submodel_id(vehicle_id, n)) for n in ("Specification", "Health")],
    }


def specification(vehicle_id: int, specs: dict[str, str]) -> dict[str, Any]:
    elements = [_property(name, value) for name, value in sorted(specs.items())]
    return _submodel(vehicle_id, "Specification", SPEC_SEMANTIC_ID, elements)


def health(score: Score, model_version: str, assessed_at: datetime | None = None) -> dict[str, Any]:
    when = (assessed_at or datetime.now(UTC)).isoformat(timespec="seconds")
    drivers = [
        {
            "modelType": "SubmodelElementCollection",
            "idShort": f"Driver{rank:02d}",
            "value": [
                _property("Feature", d.feature),
                _property("Value", d.value, "xs:double"),
                _property("Contribution", d.contribution, "xs:double"),
            ],
        }
        for rank, d in enumerate(score.drivers[:TOP_DRIVERS], start=1)
    ]
    elements = [
        _property("ModelVersion", model_version),
        _property("AssessedAt", when, "xs:dateTime"),
        _property("TimeStep", score.time_step, "xs:double"),
        _property("RiskWithin48Steps", score.risk_48, "xs:double"),
        _property("AlertWindow", WINDOWS[score.alert_window]),
        _property("WarningWindowSet", ", ".join(WINDOWS[k] for k in score.window_set)),
        {
            "modelType": "SubmodelElementList",
            "idShort": "WindowProbabilities",
            "description": [{"language": "en", "text": "Probability per window, in order: " + "; ".join(WINDOWS)}],
            "orderRelevant": True,
            "typeValueListElement": "Property",
            "valueTypeListElement": "xs:double",
            "value": [_property(None, p, "xs:double") for p in score.window_probs],
        },
        {"modelType": "SubmodelElementCollection", "idShort": "Drivers", "value": drivers},
    ]
    return _submodel(score.vehicle_id, "Health", HEALTH_SEMANTIC_ID, elements)


class TwinPublisher:
    def __init__(self, base_url: str, specs_of: SpecsLookup, interval_s: float = 2.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.specs_of = specs_of
        self.interval_s = interval_s
        self.pushed = 0
        self.failures = 0
        self._latest: dict[int, tuple[Score, str]] = {}
        self._registered: set[int] = set()

    async def on_score(self, score: Score, model_version: str) -> None:
        """Platform listener: remember only the newest score per truck."""
        self._latest[score.vehicle_id] = (score, model_version)

    async def run(self) -> None:
        limits = httpx.Limits(max_connections=8)
        async with httpx.AsyncClient(base_url=self.base_url, timeout=10, limits=limits) as client:
            while True:
                await asyncio.sleep(self.interval_s)
                await self.flush(client)

    async def flush(self, client: httpx.AsyncClient) -> None:
        batch, self._latest = self._latest, {}
        if not batch:
            return
        try:
            await self._register(client, [v for v in batch if v not in self._registered])
            results = await asyncio.gather(
                *(self._put(client, "submodels", health(s, version)) for s, version in batch.values()),
                return_exceptions=True,
            )
        except httpx.HTTPError as exc:
            results = [exc]
        failed = [r for r in results if isinstance(r, BaseException)]
        self.pushed += len(results) - len(failed)
        metrics.TWIN_PUSHES.inc(len(results) - len(failed))
        if failed:
            self.failures += len(failed)
            metrics.TWIN_FAILURES.inc(len(failed))
            log.warning("AAS repository rejected %s of %s updates: %s", len(failed), len(batch), failed[0])
            for vehicle_id, item in batch.items():  # keep them for the next round unless a newer score arrived
                self._latest.setdefault(vehicle_id, item)

    async def _register(self, client: httpx.AsyncClient, vehicle_ids: list[int]) -> None:
        if not vehicle_ids:
            return
        specs = await self.specs_of(vehicle_ids)
        for vehicle_id in vehicle_ids:
            await self._put(client, "submodels", specification(vehicle_id, specs.get(vehicle_id, {})))
            await self._put(client, "shells", shell(vehicle_id))
            self._registered.add(vehicle_id)

    async def _put(self, client: httpx.AsyncClient, collection: str, body: dict[str, Any]) -> None:
        """Create or replace: PUT the element, and POST it the first time, when the repository answers 404."""
        response = await client.put(f"/{collection}/{encode(body['id'])}", json=body)
        if response.status_code == httpx.codes.NOT_FOUND:
            response = await client.post(f"/{collection}", json=body)
        response.raise_for_status()
