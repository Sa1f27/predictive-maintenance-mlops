"""
The pipeline as Dagster assets: each step is a named data product with its dependencies, metadata and lineage.
Run `uv run dagster dev` and open http://localhost:3000 to see and materialise them.

The loop is closed by a sensor on the platform's drift verdict. On "drift" it starts the retraining job, which
trains, registers the result as challenger and exports it; serving picks it up within seconds and scores it in
shadow. Promotion stays a separate, gated step (`predmaint promote`). On "feature shift" it does not retrain: a few
features moving alone points at sensors or data, and retraining on that would teach the model the fault.
"""

from datetime import UTC, datetime, timedelta

import dagster as dg
import httpx

from predmaint.config import settings
from predmaint.data.download import download_all
from predmaint.data.manifest import DATASET_DOI, LICENCE
from predmaint.data.prepare import prepare_all
from predmaint.features.datasets import LANDMARKS_PER_VEHICLE, SEED, build_all
from predmaint.models.train import train_all
from predmaint.serving.predictor import export_bundle

FEATURES_DIR = settings.data_dir / "features"


@dg.asset(group_name="data", description="SCANIA Component X v3, downloaded and checked against pinned SHA-256 sums.")
def raw_dataset() -> dg.MaterializeResult[None]:
    paths = download_all(settings.raw_dir)
    return dg.MaterializeResult(
        metadata={"files": len(paths), "source": dg.MetadataValue.url(DATASET_DOI), "licence": LICENCE},
    )


@dg.asset(
    group_name="data",
    deps=[raw_dataset],
    description="Every table validated against its data contract and cross-checked, written as Parquet.",
)
def validated_tables() -> dg.MaterializeResult[None]:
    counts = prepare_all(settings.raw_dir, settings.processed_dir)
    return dg.MaterializeResult(metadata={k: dg.MetadataValue.int(v) for k, v in counts.items()})


@dg.asset(
    group_name="features",
    deps=[validated_tables],
    description="Training cut points with survival targets; validation and test at their last readout.",
)
def feature_tables() -> dg.MaterializeResult[None]:
    counts = build_all(settings.processed_dir, FEATURES_DIR)
    return dg.MaterializeResult(
        metadata={
            **{f"{k}_rows": dg.MetadataValue.int(v) for k, v in counts.items()},
            "landmarks_per_vehicle": LANDMARKS_PER_VEHICLE,
            "seed": SEED,
        },
    )


@dg.asset(
    group_name="models",
    deps=[feature_tables],
    description="Four models compared; the best on validation cost is registered in MLflow as the challenger. "
    "Promotion is a separate, gated step.",
)
def warning_model() -> dg.MaterializeResult[None]:
    outcome = train_all()
    best = next(r for r in outcome.reports if r.model == outcome.best)
    return dg.MaterializeResult(
        metadata={
            "best_model": outcome.best,
            "registry_version": outcome.version,
            "alias": outcome.alias,
            "validation_cost": dg.MetadataValue.float(best.validation_cost),
            "test_saving": dg.MetadataValue.float(best.test_saving),
            "c_index": dg.MetadataValue.float(best.c_index),
        },
    )


@dg.asset(
    group_name="serving",
    deps=[warning_model],
    description="Champion and challenger exported as self-contained bundles; serving hot-reloads them.",
)
def serving_bundles() -> dg.MaterializeResult[None]:
    serving = settings.data_dir / "serving"
    exported = {"champion": (export_bundle(serving / "champion", "champion") / "version.txt").read_text()}
    try:
        exported["challenger"] = (export_bundle(serving / "challenger", "challenger") / "version.txt").read_text()
    except Exception:  # no challenger registered: nothing to shadow
        exported["challenger"] = "none"
    return dg.MaterializeResult(metadata=exported)


retrain = dg.define_asset_job(
    "retrain",
    selection=[warning_model, serving_bundles],
    description="Train a new challenger on the current features and put it in shadow.",
)

MIN_HOURS_BETWEEN_RETRAINS = 24


@dg.sensor(job=retrain, minimum_interval_seconds=60, default_status=dg.DefaultSensorStatus.STOPPED)
def drift_sensor(context: dg.SensorEvaluationContext) -> dg.SensorResult | dg.SkipReason:
    """Retrain when the platform declares drift, at most once a day. Started from the Dagster UI."""
    try:
        verdict = httpx.get(f"{settings.platform_url}/monitoring/drift", timeout=10).json()
    except httpx.HTTPError as exc:
        return dg.SkipReason(f"platform unreachable: {exc}")
    status = verdict.get("status")
    if status != "drift":
        reason = "only some features shifted: check sensors and data" if status == "feature shift" else status
        return dg.SkipReason(f"no retraining: {reason}")
    last = datetime.fromisoformat(context.cursor) if context.cursor else None
    now = datetime.now(UTC)
    if last and now - last < timedelta(hours=MIN_HOURS_BETWEEN_RETRAINS):
        return dg.SkipReason(f"drift persists; last retrain started {last:%Y-%m-%d %H:%M} UTC")
    top = ", ".join(f["feature"] for f in verdict.get("top_features", [])[:3])
    return dg.SensorResult(
        run_requests=[
            dg.RunRequest(
                run_key=now.isoformat(),
                tags={"trigger": "drift", "drift_share": str(verdict["drift_share"]), "top_features": top},
            )
        ],
        cursor=now.isoformat(),
    )


defs = dg.Definitions(
    assets=[raw_dataset, validated_tables, feature_tables, warning_model, serving_bundles],
    jobs=[retrain],
    sensors=[drift_sensor],
)
