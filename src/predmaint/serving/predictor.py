"""
Online scoring with the registered champion. A truck's readout history goes through exactly the feature code used
in training (`readout_features`), so a live score equals the offline one; a test checks this on real test trucks.
"""

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import mlflow
import numpy as np
import polars as pl

from predmaint.data.schema import SENSOR_COLUMNS, SPEC_COLUMNS
from predmaint.features.build import at_last_readout, readout_features, with_specifications
from predmaint.models import registry
from predmaint.models.conformal import ConformalSets
from predmaint.models.costs import decide
from predmaint.models.explain import contributions
from predmaint.models.survival import HazardModel, WindowModel

TOP_DRIVERS = 5


def export_bundle(dest: Path, alias: str = "champion") -> Path:
    """Copy the registered model with this alias into a self-contained serving bundle at `dest`."""
    registry.configure()
    source = Path(mlflow.artifacts.download_artifacts(f"models:/{registry.MODEL_NAME}@{alias}")) / "artifacts"
    version = mlflow.MlflowClient().get_model_version_by_alias(registry.MODEL_NAME, alias).version
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "conformal.json"):
        shutil.copy2(source / name, dest / name)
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

    @classmethod
    def from_dir(cls, bundle: Path) -> "Predictor":
        """Load an exported bundle: model.joblib, conformal.json and version.txt. No MLflow needed at serving time."""
        thresholds = json.loads((bundle / "conformal.json").read_text())
        return cls(
            model=joblib.load(bundle / "model.joblib"),
            conformal=ConformalSets(alpha=thresholds["alpha"], thresholds=np.array(thresholds["thresholds"])),
            version=(bundle / "version.txt").read_text().strip(),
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
        table = self.features(readouts, specs).sort("vehicle_id")
        probs = self.model.window_probs(table)
        alerts = decide(probs)
        sets = self.conformal.predict(probs)
        drivers = self._drivers(table)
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
