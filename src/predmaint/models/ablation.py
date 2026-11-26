"""
Do the sensor features earn their place? The champion model retrained on nested feature sets: age only, age plus
the truck specification, then everything. Age alone is a strong predictor (older trucks fail more), so any claim
about degradation signal has to beat it.
"""

from dataclasses import replace

import polars as pl

from predmaint.data.schema import SPEC_COLUMNS
from predmaint.models.data import NOT_FEATURES, Tables
from predmaint.models.evaluate import Report, evaluate
from predmaint.models.survival import HazardModel

FEATURE_SETS: dict[str, list[str] | None] = {
    "age only": ["age", "n_readouts"],
    "age and specification": ["age", "n_readouts", *SPEC_COLUMNS],
    "all features": None,  # everything
}


def _subset(table: pl.DataFrame, features: list[str] | None) -> pl.DataFrame:
    if features is None:
        return table
    return table.select([c for c in table.columns if c in NOT_FEATURES or c in features])


def run(tables: Tables) -> pl.DataFrame:
    rows: list[dict[str, float | str]] = []
    for name, features in FEATURE_SETS.items():
        subset = replace(
            tables,
            train=_subset(tables.train, features),
            holdout=_subset(tables.holdout, features),
            validation=_subset(tables.validation, features),
            test=_subset(tables.test, features),
        )
        report: Report = evaluate(HazardModel().fit(subset.train), subset)
        rows.append({"features": name, **{k: v for k, v in report.as_dict().items() if k != "model"}})
    return pl.DataFrame(rows)
