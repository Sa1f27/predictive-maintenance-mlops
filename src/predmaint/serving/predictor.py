"""
Online scoring with the registered champion. A truck's readout history goes through exactly the feature code used
in training (`readout_features`), so a live score equals the offline one; a test checks this on real test trucks.
"""

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import polars as pl

from predmaint.config import settings
from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS
from predmaint.features.build import at_last_readout, readout_features, with_specifications
from predmaint.models import registry
from predmaint.models.conformal import ConformalSets
from predmaint.models.costs import decide
from predmaint.models.data import load
from predmaint.models.explain import contributions
from predmaint.models.survival import HazardModel, WindowModel
from predmaint.monitoring.drift import build_reference

TOP_DRIVERS = 5
REFERENCE_ROWS = 20_000


def monitored_features(model: WindowModel) -> list[str]:
    """The numeric features a model actually uses: what drift monitoring watches."""
    columns: list[str] = getattr(model, "columns", [])
    return [c for c in columns if c not in SPEC_COLUMNS and c != "interval"]


def reference_profile(model: WindowModel, seed: int = 0) -> dict[str, Any]:
    """Drift reference from the training holdout: trucks the model never saw, at random points in their life."""
    holdout = load(settings.data_dir / "features").holdout
    sample = holdout.sample(min(REFERENCE_ROWS, holdout.height), seed=seed)
    risk = 1.0 - model.window_probs(sample)[:, 0]
    return build_reference(sample, monitored_features(model), risk)


def export_bundle(dest: Path, alias: str = "champion") -> Path:
    """
    Copy the registered model with this alias into a self-contained serving bundle at `dest`: the model, its
    conformal thresholds, its drift reference and its version. The version file is written last, because serving
    watches it to hot-reload: a reader never sees a new version with old files.
    """
    registry.configure()
    source = Path(mlflow.artifacts.download_artifacts(f"models:/{registry.MODEL_NAME}@{alias}")) / "artifacts"
    version = mlflow.MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, alias).version
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "conformal.json"):
        shutil.copy2(source / name, dest / name)
    reference = reference_profile(joblib.load(dest / "model.joblib"))
    (dest / "reference.json").write_text(json.dumps(reference))
    (dest / "version.txt").write_text(str(version))
    return dest


@dataclass(frozen=True)
class Driver:
    feature: str
    value: float | None  # None for categorical features such as the truck specification
    contribution: float  # push on imminent-failure log-odds; positive raises the risk


@dataclass(frozen=True)
class Score:
    vehicle_id: int
    time_step: float
    window_probs: list[float]
    alert_window: int
    window_set: list[int]
    risk_48: float  # probability of failing within 48 time steps
    drivers: list[Driver] = field(default_factory=list)


def _finite(x: float) -> float | None:
    """JSON has no NaN or infinity; a missing number is null."""
    return float(x) if np.isfinite(x) else None


@dataclass
class Predictor:
    model: WindowModel
    conformal: ConformalSets
    version: str
    reference: dict[str, Any] | None = None

    @classmethod
    def from_dir(cls, bundle: Path) -> "Predictor":
        """Load an exported bundle. No MLflow needed at serving time."""
        thresholds = json.loads((bundle / "conformal.json").read_text())
        reference = bundle / "reference.json"
        return cls(
            model=joblib.load(bundle / "model.joblib"),
            conformal=ConformalSets(alpha=thresholds["alpha"], thresholds=np.array(thresholds["thresholds"])),
            version=(bundle / "version.txt").read_text().strip(),
            reference=json.loads(reference.read_text()) if reference.exists() else None,
        )

    @classmethod
    def from_registry(cls, alias: str = "champion") -> "Predictor":
        with tempfile.TemporaryDirectory() as tmp:
            return cls.from_dir(export_bundle(Path(tmp), alias))

    def features(self, readouts: pl.DataFrame, specs: pl.DataFrame) -> pl.DataFrame:
        """Each vehicle's features at its latest readout."""
        latest = at_last_readout(readout_features(readouts.select("vehicle_id", "time_step", *SENSOR_COLUMNS).lazy()))
        return with_specifications(latest, specs.select("vehicle_id", *SPEC_COLUMNS).lazy()).collect()

    def score(self, readouts: pl.DataFrame, specs: pl.DataFrame) -> list[Score]:
        return self.assess(self.features(readouts, specs))

    def assess(self, table: pl.DataFrame, explain: bool = True) -> list[Score]:
        """
        Score a feature table, one row per vehicle. Split from `features` so two models can share one build.
        Without `explain`, no drivers are computed: a shadow model's drivers are never shown, and TreeSHAP costs
        about as much as the prediction itself.
        """
        table = table.sort("vehicle_id")
        probs = self.model.window_probs(table)
        alerts = decide(probs)
        sets = self.conformal.predict(probs)
        drivers = self._drivers(table) if explain else [[] for _ in range(table.height)]
        return [
            Score(
                vehicle_id=int(table["vehicle_id"][i]),
                time_step=float(table["time_step"][i]),
                window_probs=[float(p) for p in probs[i]],
                alert_window=int(alerts[i]),
                window_set=[int(k) for k in np.flatnonzero(sets[i])],
                risk_48=float(1.0 - probs[i, 0]),
                drivers=drivers[i],
            )
            for i in range(table.height)
        ]

    def _drivers(self, table: pl.DataFrame) -> list[list[Driver]]:
        if not isinstance(self.model, HazardModel):
            return [[] for _ in range(table.height)]
        names, contrib = contributions(self.model, table)
        numeric = {n: table[n].to_numpy() for n in names if n not in SPEC_COLUMNS}
        out = []
        for i in range(table.height):
            top = np.argsort(-np.abs(contrib[i]))[:TOP_DRIVERS]
            out.append(
                [
                    Driver(
                        names[j], _finite(numeric[names[j]][i]) if names[j] in numeric else None, float(contrib[i, j])
                    )
                    for j in top
                ]
            )
        return out
