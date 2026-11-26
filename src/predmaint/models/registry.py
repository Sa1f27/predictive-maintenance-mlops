"""
The deployable model in the MLflow registry. One prediction returns everything a maintenance planner needs:
the five window probabilities, the cost-optimal alert and the 90% conformal set of windows.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import polars as pl
from mlflow.pyfunc.model import PythonModel

from predmaint.config import settings
from predmaint.models.conformal import ConformalSets
from predmaint.models.costs import decide

MODEL_NAME = "component-x-warning-model"
EXPERIMENT = "component-x"


def tracking_uri() -> str:
    db = settings.data_dir / "mlflow" / "mlflow.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db.as_posix()}"


def configure() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        artifacts = (settings.data_dir / "mlflow" / "artifacts").resolve()
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(EXPERIMENT)


class WarningModel(PythonModel):
    """Wraps any fitted window model with its decision rule and conformal thresholds."""

    def load_context(self, context: Any) -> None:
        self.model = joblib.load(context.artifacts["model"])
        thresholds = json.loads(Path(context.artifacts["conformal"]).read_text())
        self.conformal = ConformalSets(alpha=thresholds["alpha"], thresholds=np.array(thresholds["thresholds"]))

    def predict(self, context: Any, model_input: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
        probs = self.model.window_probs(pl.from_pandas(model_input))
        sets = self.conformal.predict(probs)
        out = pd.DataFrame(probs, columns=[f"p_window_{k}" for k in range(probs.shape[1])])
        out["alert_window"] = decide(probs)
        out["window_set"] = [[int(k) for k in np.flatnonzero(row)] for row in sets]
        return out


def champion_cost(client: mlflow.MlflowClient) -> float | None:
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except mlflow.exceptions.MlflowException:
        return None
    if version.run_id is None:
        return None
    return float(client.get_run(version.run_id).data.metrics["validation_cost"])
