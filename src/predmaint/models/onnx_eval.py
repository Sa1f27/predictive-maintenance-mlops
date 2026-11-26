"""
Should serving run the champion through ONNX Runtime instead of LightGBM? Measured, not assumed:

- parity: the same window probabilities and, what matters, the same cost-optimal alert on every validation truck.
  ONNX tree ensembles compare in 32-bit floats; LightGBM thresholds are 64-bit, and rates here reach millions, so
  rows near a split can fall the other way;
- speed: one live micro-batch (40 trucks) and the whole validation set, LightGBM against ONNX Runtime.

Needs the optional group: `uv sync --group onnx`, then `predmaint onnx-eval`.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxmltools
import onnxruntime as ort
import polars as pl
from onnxmltools.convert.common.data_types import FloatTensorType

from predmaint.config import settings
from predmaint.models.costs import decide
from predmaint.models.survival import INTERVALS, HazardModel, to_pandas
from predmaint.models.windows import window_probs
from predmaint.serving.predictor import Predictor

Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class OnnxReport:
    rows: int
    max_prob_gap: float
    alert_agreement: float
    lightgbm_ms_batch: float
    onnx_ms_batch: float
    lightgbm_ms_all: float
    onnx_ms_all: float


def _matrix(model: HazardModel, table: pl.DataFrame) -> Floats:
    """The booster's input as one float matrix; category codes are the category values (categories are 0..63)."""
    frame = to_pandas(table.with_columns(pl.lit(0, dtype=pl.Int32).alias("interval")), model.columns)
    for column in frame.columns:
        if frame[column].dtype.name == "category":
            codes = frame[column].cat.codes.astype(np.float64)
            frame[column] = codes.where(codes >= 0)  # code -1 is a missing category
    return np.asarray(frame.to_numpy(dtype=np.float64))


def _onnx_session(model: HazardModel, n_features: int) -> Any:
    onx = onnxmltools.convert_lightgbm(
        model.booster, initial_types=[("input", FloatTensorType([None, n_features]))], zipmap=False
    )
    options = ort.SessionOptions()
    options.log_severity_level = 3  # the converter declares the label output as shape [1]; ORT warns on every run
    return ort.InferenceSession(onx.SerializeToString(), options, providers=["CPUExecutionProvider"])


def _hazards(predict: Callable[[Floats], Floats], x: Floats) -> Floats:
    out = np.empty((x.shape[0], len(INTERVALS)))
    for j in range(len(INTERVALS)):
        x[:, -1] = j  # the interval is the last column
        out[:, j] = predict(x)
    return out


def _probs(hazards: Floats) -> Floats:
    return window_probs(np.cumprod(1.0 - hazards, axis=1))


def _ms(fn: Callable[[], object], repeat: int) -> float:
    fn()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    return (time.perf_counter() - start) / repeat * 1000


def evaluate() -> OnnxReport:
    predictor = Predictor.from_dir(settings.data_dir / "serving" / "champion")
    model = predictor.model
    if not isinstance(model, HazardModel) or model.booster is None:
        raise TypeError("the ONNX evaluation covers the LightGBM hazard champion")
    table = pl.read_parquet(settings.data_dir / "features" / "validation_features.parquet")
    x = _matrix(model, table)
    session = _onnx_session(model, x.shape[1])
    booster = model.booster

    def lgb_predict(m: Floats) -> Floats:
        # A plain matrix: LightGBM reads categorical columns as category values, which here equal the codes.
        return np.asarray(booster.predict(m), dtype=np.float64)

    def onnx_predict(m: Floats) -> Floats:  # the ONNX tree operator takes 32-bit floats
        return np.asarray(session.run(None, {"input": m.astype(np.float32)})[1][:, 1], dtype=np.float64)

    reference = model.window_probs(table)  # the production path, for the record
    lgb_probs = _probs(_hazards(lgb_predict, x.copy()))
    onnx_probs = _probs(_hazards(onnx_predict, x.copy()))
    assert np.allclose(reference, lgb_probs, atol=1e-9), "matrix input must reproduce the production path"

    batch = x[:40].copy()
    return OnnxReport(
        rows=table.height,
        max_prob_gap=float(np.abs(lgb_probs - onnx_probs).max()),
        alert_agreement=float((decide(lgb_probs) == decide(onnx_probs)).mean()),
        lightgbm_ms_batch=_ms(lambda: _hazards(lgb_predict, batch.copy()), 50),
        onnx_ms_batch=_ms(lambda: _hazards(onnx_predict, batch.copy()), 50),
        lightgbm_ms_all=_ms(lambda: _hazards(lgb_predict, x.copy()), 5),
        onnx_ms_all=_ms(lambda: _hazards(onnx_predict, x.copy()), 5),
    )
