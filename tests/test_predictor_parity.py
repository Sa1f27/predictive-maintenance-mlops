"""
Live scores must equal offline scores: the online path rebuilds features from raw readouts, the offline path reads the
feature table built by the pipeline. Runs on real test trucks when the data and a champion model are present.
"""

import numpy as np
import polars as pl
import pytest

from predmaint.config import settings
from predmaint.models.data import feature_columns
from predmaint.serving.predictor import Predictor

PROCESSED = settings.processed_dir
FEATURES = settings.data_dir / "features"
needs_data = pytest.mark.skipif(
    not (PROCESSED / "test_readouts.parquet").exists() or not (settings.data_dir / "mlflow" / "mlflow.db").exists(),
    reason="needs the prepared dataset and a trained champion (predmaint prepare, features, train)",
)


@needs_data
def test_online_score_equals_offline_score() -> None:
    predictor = Predictor.from_registry()
    offline = pl.read_parquet(FEATURES / "test_features.parquet").sort("vehicle_id").head(50)
    ids = offline["vehicle_id"].to_list()
    readouts = pl.read_parquet(PROCESSED / "test_readouts.parquet").filter(pl.col("vehicle_id").is_in(ids))
    specs = pl.read_parquet(PROCESSED / "test_specifications.parquet").filter(pl.col("vehicle_id").is_in(ids))

    online = predictor.features(readouts, specs).sort("vehicle_id")
    cols = feature_columns(offline)
    numeric = [c for c in cols if online[c].dtype.is_numeric()]
    np.testing.assert_allclose(online.select(numeric).to_numpy(), offline.select(numeric).to_numpy(), rtol=1e-9)

    live = np.array([s.window_probs for s in predictor.score(readouts, specs)])
    batch = predictor.model.window_probs(offline)
    np.testing.assert_allclose(live, batch, rtol=1e-9, atol=1e-12)
