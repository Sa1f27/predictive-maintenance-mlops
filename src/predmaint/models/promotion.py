"""
Champion and challenger. Training never replaces the model in service: a new model is registered as `challenger`,
exported, and scored in shadow on live traffic next to the champion. Promotion is a separate, gated step:

1. Offline: the challenger's validation cost under SCANIA's cost matrix must be lower than the champion's.
2. Shadow: it must have assessed enough live trucks next to the champion for the comparison to mean something.
3. Workshop load: it must not raise the share of trucks sent to the workshop by more than a set margin, because a
   sudden jump in workshop visits is a planning decision for people, not something a model rollout should cause.

A promotion keeps the old champion under the `previous` alias, so `predmaint rollback` is one command.
"""

import shutil
from dataclasses import dataclass, field
from typing import Any

import mlflow
import psycopg
from psycopg.rows import dict_row

from predmaint.config import settings
from predmaint.models import registry
from predmaint.serving.predictor import export_bundle
from predmaint.serving.store import SHADOW_SUMMARY, shadow_row

MIN_SHADOW = 500
MAX_ALERT_RATE_INCREASE = 0.05


@dataclass(frozen=True)
class Evidence:
    champion: str
    challenger: str
    champion_cost: float
    challenger_cost: float
    shadow_assessments: int
    alert_agreement: float | None = None
    alert_rate_change: float | None = None


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool | None  # None: shown for information, not part of the decision
    detail: str


@dataclass(frozen=True)
class Decision:
    promote: bool
    checks: list[Check] = field(default_factory=list)

    @property
    def reasons(self) -> list[str]:
        return [c.detail for c in self.checks]


def decide(e: Evidence, min_shadow: int = MIN_SHADOW, max_alert_increase: float = MAX_ALERT_RATE_INCREASE) -> Decision:
    cost_ok = e.challenger_cost < e.champion_cost
    checks = [
        Check(
            "cost",
            cost_ok,
            f"validation cost {e.challenger_cost:,.0f} against the champion's {e.champion_cost:,.0f}: "
            + ("lower" if cost_ok else "not lower"),
        ),
        Check(
            "shadow",
            e.shadow_assessments >= min_shadow,
            f"{e.shadow_assessments} shadow assessments, {min_shadow} required",
        ),
    ]
    if e.alert_rate_change is None:
        checks.append(Check("workshop load", False, "no shadow alert rate to compare"))
    else:
        checks.append(
            Check(
                "workshop load",
                e.alert_rate_change <= max_alert_increase,
                f"workshop alert rate change {e.alert_rate_change:+.1%}, at most {max_alert_increase:+.0%}",
            )
        )
    if e.alert_agreement is not None:
        checks.append(Check("agreement", None, f"alert agreement with the champion {e.alert_agreement:.1%}"))
    return Decision(all(c.passed for c in checks if c.passed is not None), checks)


def _version_cost(client: mlflow.MlflowClient, alias: str) -> tuple[str, float]:
    version = client.get_model_version_by_alias(registry.MODEL_NAME, alias)
    assert version.run_id is not None
    return str(version.version), float(client.get_run(version.run_id).data.metrics["validation_cost"])


def _shadow(challenger: str) -> dict[str, Any]:
    with psycopg.connect(settings.database_url) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(SHADOW_SUMMARY, (challenger,))
        return shadow_row(cur.fetchone())


def gather() -> Evidence:
    registry.configure()
    client = mlflow.MlflowClient()
    champion, champion_cost = _version_cost(client, "champion")
    challenger, challenger_cost = _version_cost(client, "challenger")
    shadow = _shadow(challenger)
    return Evidence(
        champion=champion,
        challenger=challenger,
        champion_cost=champion_cost,
        challenger_cost=challenger_cost,
        shadow_assessments=shadow["assessments"],
        alert_agreement=shadow["alert_agreement"],
        alert_rate_change=shadow["alert_rate_change"],
    )


def promote(evidence: Evidence) -> None:
    """Swap the aliases, keep the old champion as `previous`, and export: serving hot-reloads the new champion."""
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(registry.MODEL_NAME, "previous", evidence.champion)
    client.set_registered_model_alias(registry.MODEL_NAME, "champion", evidence.challenger)
    client.delete_registered_model_alias(registry.MODEL_NAME, "challenger")
    serving = settings.data_dir / "serving"
    shutil.rmtree(serving / "challenger", ignore_errors=True)
    export_bundle(serving / "champion", "champion")


def rollback() -> str:
    """Put the previous champion back in service. Returns its version."""
    registry.configure()
    client = mlflow.MlflowClient()
    previous = client.get_model_version_by_alias(registry.MODEL_NAME, "previous")
    client.set_registered_model_alias(registry.MODEL_NAME, "champion", previous.version)
    client.delete_registered_model_alias(registry.MODEL_NAME, "previous")
    export_bundle(settings.data_dir / "serving" / "champion", "champion")
    return str(previous.version)
