"""
The same report for every model:

- survival quality on held-out training vehicles, which still have true repair times: Harrell's C-index,
  time-dependent AUC at each horizon, integrated Brier score
- SCANIA's total cost on the validation set (for choosing between models) and the test set (scored once), with
  the Bayes-optimal decision and a bootstrap interval on the saving against never alerting
"""

from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
import polars as pl
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, integrated_brier_score

from predmaint.models.costs import decide, savings_interval, total_cost
from predmaint.models.data import Tables, survival_array
from predmaint.models.survival import WindowModel
from predmaint.models.windows import HORIZONS

Floats = npt.NDArray[np.float64]


def survival_from_windows(probs: Floats) -> Floats:
    """S(6), S(12), S(24), S(48) back from window probabilities, so every model is scored the same way."""
    p0, p1, p2, p3 = probs[:, 0], probs[:, 1], probs[:, 2], probs[:, 3]
    return np.column_stack([p0 + p1 + p2 + p3, p0 + p1 + p2, p0 + p1, p0])


@dataclass(frozen=True)
class Report:
    model: str
    c_index: float
    auc_6: float
    auc_12: float
    auc_24: float
    auc_48: float
    integrated_brier: float
    validation_cost: float
    test_cost: float
    test_cost_never_alert: float
    test_saving: float
    test_saving_low: float
    test_saving_high: float

    def as_dict(self) -> dict[str, float | str]:
        return asdict(self)


def survival_metrics(model: WindowModel, tables: Tables) -> dict[str, float]:
    surv = survival_from_windows(model.window_probs(tables.holdout))
    y_train, y_test = survival_array(tables.train), survival_array(tables.holdout)
    risk = 1.0 - surv[:, 3]  # probability of failing within 48 steps
    c_index = concordance_index_censored(y_test["event"], y_test["time"], risk)[0]
    times = np.array(HORIZONS)
    aucs = [cumulative_dynamic_auc(y_train, y_test, 1.0 - surv[:, i], [t])[0][0] for i, t in enumerate(times)]
    ibs = integrated_brier_score(y_train, y_test, surv, times)
    return {
        "c_index": float(c_index),
        **{f"auc_{int(t)}": float(a) for t, a in zip(times, aucs, strict=True)},
        "integrated_brier": float(ibs),
    }


def cost_metrics(model: WindowModel, tables: Tables) -> dict[str, float]:
    y_val = tables.validation["class_label"].to_numpy()
    y_test = tables.test["class_label"].to_numpy()
    test_pred = decide(model.window_probs(tables.test))
    saving, low, high = savings_interval(y_test, test_pred)
    return {
        "validation_cost": total_cost(y_val, decide(model.window_probs(tables.validation))),
        "test_cost": total_cost(y_test, test_pred),
        "test_cost_never_alert": total_cost(y_test, np.zeros_like(y_test)),
        "test_saving": saving,
        "test_saving_low": low,
        "test_saving_high": high,
    }


def evaluate(model: WindowModel, tables: Tables) -> Report:
    return Report(model=model.name, **survival_metrics(model, tables), **cost_metrics(model, tables))


def reports_table(reports: list[Report]) -> pl.DataFrame:
    return pl.DataFrame([r.as_dict() for r in reports]).sort("validation_cost")
