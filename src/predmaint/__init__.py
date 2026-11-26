"""Predictive maintenance on the SCANIA Component X fleet dataset."""

import os

# MLflow prints a hint about its tracing skill on every import; it is noise in a CLI and in service logs.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
