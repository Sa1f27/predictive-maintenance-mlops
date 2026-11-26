"""
The HTTP API: fleet overview, vehicle detail, and a REST path into the same ingest the Unified Namespace uses.
Run with `predmaint serve`; interactive docs at /docs.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from predmaint.config import settings
from predmaint.copilot.agent import Copilot, default_client
from predmaint.copilot.tools import FleetTools
from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS
from predmaint.models import promotion
from predmaint.monitoring.report import render
from predmaint.serving import decisions, upload
from predmaint.serving.platform import Platform
from predmaint.serving.predictor import Predictor
from predmaint.serving.store import Store, to_json
from predmaint.twin.aas import TwinPublisher


class ReadoutIn(BaseModel):
    time_step: float = Field(ge=0)
    values: dict[str, float | None] = Field(description="Cumulative counter and histogram values by column name")


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    history: list[dict[str, Any]] = Field(default_factory=list, description="Earlier user and assistant turns")


class VehicleIn(BaseModel):
    specs: dict[str, str] = Field(description=f"The truck specification: {', '.join(SPEC_COLUMNS)}")


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    pool = AsyncConnectionPool(settings.database_url, min_size=1, max_size=10, open=False)
    await pool.open(wait=True, timeout=30)
    store = Store(pool)
    await store.migrate(settings.readout_retention_days, settings.prediction_retention_days)
    serving = settings.data_dir / "serving"
    predictor = await asyncio.to_thread(Predictor.from_dir, serving / "champion")
    challenger = None
    if (serving / "challenger" / "version.txt").exists():
        challenger = await asyncio.to_thread(Predictor.from_dir, serving / "challenger")
        if challenger.version == predictor.version:
            challenger = None
    platform = Platform(store, predictor, challenger)
    app.state.platform = platform
    tasks = [
        asyncio.create_task(platform.run_scorer()),
        asyncio.create_task(platform.watch_models(serving)),
        asyncio.create_task(platform.run_drift()),
    ]
    if settings.mqtt_host:
        tasks.append(asyncio.create_task(platform.consume(settings.mqtt_host, settings.mqtt_port)))
    app.state.twin = None
    if settings.aas_url:
        twin = TwinPublisher(settings.aas_url, store.specs)
        platform.listeners.append(twin.on_score)
        app.state.twin = twin
        tasks.append(asyncio.create_task(twin.run()))
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await pool.close()


app = FastAPI(
    title="Predictive maintenance: SCANIA Component X",
    description="Failure risk, cost-optimal alerts and conformal warning windows for a live truck fleet.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])


def _platform() -> Platform:
    platform: Platform = app.state.platform
    return platform


@app.get("/health")
async def health() -> dict[str, Any]:
    platform = _platform()
    return {
        "status": "ok",
        "model_version": platform.predictor.version,
        "sequence_gaps": platform.sequence_gaps,
        "duplicates_ignored": platform.duplicates,
        "scored": platform.scored,
        "queued": platform.queued,
        "twin": {"pushed": twin.pushed, "failures": twin.failures} if (twin := app.state.twin) else None,
    }


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/models")
async def models() -> dict[str, Any]:
    """The models in service and, when a challenger runs in shadow, how it compares with the champion so far."""
    platform = _platform()
    challenger = platform.challenger
    return {
        "champion": platform.predictor.version,
        "challenger": challenger.version if challenger else None,
        "shadow": await platform.store.shadow_summary(challenger.version) if challenger else None,
    }


@app.get("/monitoring/drift")
async def drift() -> dict[str, Any]:
    monitor = _platform().monitor
    if monitor is None:
        raise HTTPException(503, "the champion bundle has no drift reference; re-export it with predmaint export")
    return (await asyncio.to_thread(monitor.status)).as_dict()


@app.get("/monitoring/report", response_class=HTMLResponse)
async def drift_report() -> str:
    platform = _platform()
    if platform.monitor is None:
        raise HTTPException(503, "the champion bundle has no drift reference; re-export it with predmaint export")
    return await asyncio.to_thread(render, platform.monitor, platform.predictor.version)


@app.post("/copilot")
async def copilot(body: Question) -> dict[str, Any]:
    """Ask the maintenance copilot. The answer comes with every tool call it made and that call's result."""
    if getattr(app.state, "copilot", None) is None:
        try:
            client = default_client()
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        # The copilot reads through the public API, the same way an MCP client would.
        app.state.copilot = Copilot(client, FleetTools(f"http://127.0.0.1:{settings.api_port}"))
    agent: Copilot = app.state.copilot
    history = [m for m in body.history if m.get("role") in {"user", "assistant"}][-10:]
    try:
        return (await agent.ask(body.question, history)).as_dict()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"the language model did not answer: {exc.__class__.__name__}") from exc


@app.get("/fleet")
async def fleet() -> list[dict[str, Any]]:
    return list(to_json(await _platform().store.fleet()))


@app.get("/vehicles/{vehicle_id}")
async def vehicle(vehicle_id: int) -> dict[str, Any]:
    info = await _platform().store.vehicle(vehicle_id)
    if info is None:
        raise HTTPException(404, f"vehicle {vehicle_id} is not known")
    return dict(to_json(info))


@app.get("/vehicles/{vehicle_id}/decision")
async def vehicle_decision(vehicle_id: int) -> dict[str, Any]:
    """The expected cost of every possible decision for this truck, and which one is recommended."""
    info = await _platform().store.vehicle(vehicle_id)
    if info is None or not info["predictions"]:
        raise HTTPException(404, f"vehicle {vehicle_id} has not been assessed")
    return {"vehicle_id": vehicle_id, **decisions.explain(list(info["predictions"][-1]["window_probs"]))}


@app.get("/workshop/plan")
async def workshop_plan(slots: int = Query(10, ge=0, le=500)) -> dict[str, Any]:
    """Fill this many workshop slots with the trucks where acting now saves the most expected cost."""
    return decisions.plan(list(to_json(await _platform().store.fleet())), slots)


@app.post("/score/upload")
async def score_upload(
    readouts: Annotated[UploadFile, File(description="SCANIA operational readouts CSV")],
    specifications: Annotated[UploadFile, File(description="SCANIA specifications CSV")],
) -> dict[str, Any]:
    """Score trucks from files in SCANIA's published format, each at its last readout. Nothing is stored."""
    try:
        table, specs = upload.parse(await readouts.read(), await specifications.read())
    except upload.UploadError as exc:
        raise HTTPException(422, str(exc)) from exc
    predictor = _platform().predictor
    scores = await asyncio.to_thread(predictor.score, table, specs)
    return {
        "model_version": predictor.version,
        "trucks": len(scores),
        "readouts": table.height,
        "scores": [
            {
                **asdict(s),
                "recommended_action": decisions.ACTIONS[s.alert_window],
                "likely_windows": [decisions.WINDOWS[k] for k in s.window_set],
                "expected_saving_against_no_action": decisions.explain(s.window_probs)[
                    "expected_saving_against_no_action"
                ],
            }
            for s in sorted(scores, key=lambda s: -s.risk_48)
        ],
    }


@app.get("/models/gate")
async def promotion_gate() -> dict[str, Any]:
    """The promotion gate's verdict on the current challenger, with its reasons. Changes nothing."""
    try:
        evidence = await asyncio.to_thread(promotion.gather)
    except Exception as exc:
        raise HTTPException(503, f"no challenger to judge, or the registry is unavailable: {exc}") from exc
    decision = promotion.decide(evidence)
    return {
        "evidence": asdict(evidence),
        "promote": decision.promote,
        "checks": [asdict(c) for c in decision.checks],
        "reasons": decision.reasons,
    }


@app.post("/models/promote")
async def promote() -> dict[str, Any]:
    """Promote the challenger only if it passes the gate; serving reloads the new champion within seconds."""
    try:
        evidence = await asyncio.to_thread(promotion.gather)
    except Exception as exc:
        raise HTTPException(503, f"no challenger to judge, or the registry is unavailable: {exc}") from exc
    decision = promotion.decide(evidence)
    if not decision.promote:
        raise HTTPException(409, {"promote": False, "reasons": decision.reasons})
    await asyncio.to_thread(promotion.promote, evidence)
    return {
        "promote": True,
        "champion": evidence.challenger,
        "previous": evidence.champion,
        "reasons": decision.reasons,
    }


@app.put("/vehicles/{vehicle_id}", status_code=204)
async def register(vehicle_id: int, body: VehicleIn) -> None:
    missing = set(SPEC_COLUMNS) - body.specs.keys()
    if missing:
        raise HTTPException(422, f"missing specification fields: {sorted(missing)}")
    await _platform().register(vehicle_id, body.specs)


@app.post("/vehicles/{vehicle_id}/readouts")
async def add_readout(vehicle_id: int, body: ReadoutIn) -> dict[str, Any]:
    unknown = body.values.keys() - set(SENSOR_COLUMNS)
    if unknown:
        raise HTTPException(422, f"unknown sensor columns: {sorted(unknown)[:5]}")
    platform = _platform()
    try:
        score = await platform.ingest(vehicle_id, body.time_step, body.values)
    except LookupError as exc:
        raise HTTPException(409, str(exc)) from exc
    if score is None:  # already received: return the score it got the first time
        previous = await platform.store.latest_score(vehicle_id, body.time_step)
        return dict(to_json(previous or {}))
    return asdict(score)
