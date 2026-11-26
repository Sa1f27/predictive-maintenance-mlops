"""
Train every model, log each run to MLflow and register the best on validation cost. The very first model becomes
`champion`; every later one becomes `challenger` and has to earn promotion through the gate in `promotion.py`
(better offline, then proven in shadow on live traffic), so a retrain never replaces production by itself.
The test set is scored for the record but never used to choose anything.
"""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import mlflow
import numpy as np
import polars as pl

from predmaint.config import settings
from predmaint.models import registry
from predmaint.models.conformal import calibrate, coverage_by_window
from predmaint.models.data import feature_columns, load
from predmaint.models.evaluate import Report, evaluate
from predmaint.models.explain import contributions, global_importance
from predmaint.models.survival import HazardModel, WindowModel, all_models

ALPHA = 0.1


@dataclass(frozen=True)
class Outcome:
    reports: list[Report]
    best: str
    version: str
    alias: str


def _log_report(report: Report) -> None:
    mlflow.log_metrics({k: v for k, v in report.as_dict().items() if isinstance(v, float)})


def train_all() -> Outcome:
    registry.configure()
    tables = load(settings.data_dir / "features")
    fitted: dict[str, tuple[WindowModel, Report, str]] = {}

    for model in all_models():
        with mlflow.start_run(run_name=model.name) as run:
            mlflow.log_params({"model": model.name, "train_rows": tables.train.height, "alpha": ALPHA})
            model.fit(tables.train)
            report = evaluate(model, tables)
            _log_report(report)
            fitted[model.name] = (model, report, run.info.run_id)

    best_name = min(fitted, key=lambda n: fitted[n][1].validation_cost)
    model, report, run_id = fitted[best_name]

    with mlflow.start_run(run_id=run_id), tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        val_probs = model.window_probs(tables.validation)
        conformal = calibrate(val_probs, tables.validation["class_label"].to_numpy(), alpha=ALPHA)
        test_sets = conformal.predict(model.window_probs(tables.test))
        coverage = coverage_by_window(test_sets, tables.test["class_label"].to_numpy())
        mlflow.log_metrics({f"test_coverage_window_{k}": v for k, v in coverage.items()})
        mlflow.log_metric("test_mean_set_size", float(test_sets.sum(axis=1).mean()))

        (out / "conformal.json").write_text(
            json.dumps({"alpha": ALPHA, "thresholds": conformal.thresholds.tolist()}, indent=2)
        )
        joblib.dump(model, out / "model.joblib")
        if isinstance(model, HazardModel):
            names, contrib = contributions(model, tables.validation)
            global_importance(names, contrib).write_csv(out / "feature_importance.csv")
            mlflow.log_artifact(str(out / "feature_importance.csv"))

        example = tables.validation.select(feature_columns(tables.validation)).head(3).to_pandas()
        info = mlflow.pyfunc.log_model(
            name="warning_model",
            python_model=registry.WarningModel(),
            artifacts={"model": str(out / "model.joblib"), "conformal": str(out / "conformal.json")},
            input_example=example,
            registered_model_name=registry.MODEL_NAME,
        )

    client = mlflow.MlflowClient()
    version = str(info.registered_model_version)
    alias = "champion" if registry.champion_cost(client) is None else "challenger"
    client.set_registered_model_alias(registry.MODEL_NAME, alias, version)

    reports_dir = settings.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([r.as_dict() for _, r, _ in fitted.values()]).write_csv(reports_dir / "model_comparison.csv")
    (reports_dir / "champion.json").write_text(
        json.dumps(
            {
                "model": best_name,
                "version": version,
                "alias": alias,
                "conformal_coverage_test": coverage,
                "mean_set_size_test": float(np.mean(test_sets.sum(axis=1))),
            },
            indent=2,
        )
    )
    return Outcome(reports=[r for _, r, _ in fitted.values()], best=best_name, version=version, alias=alias)
