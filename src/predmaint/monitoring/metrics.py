"""Prometheus metrics, served on the API's /metrics. Names follow the Prometheus conventions (unit suffixes, _total)."""

from prometheus_client import Counter, Gauge, Histogram

READOUTS = Counter("predmaint_readouts_total", "Readouts stored")
DUPLICATES = Counter("predmaint_duplicate_readouts_total", "Repeated deliveries ignored (MQTT QoS 1 is at least once)")
SEQUENCE_GAPS = Counter("predmaint_sparkplug_sequence_gaps_total", "Sparkplug B sequence numbers skipped")

SCORED = Counter("predmaint_scored_total", "Vehicle assessments made", ["role"])
BATCH_SECONDS = Histogram(
    "predmaint_scoring_batch_seconds",
    "Time to score one micro-batch, features included",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
BATCH_SIZE = Histogram(
    "predmaint_scoring_batch_size", "Vehicles per micro-batch", buckets=(1, 2, 5, 10, 20, 40, 80, 160, 320, 512)
)
QUEUE = Gauge("predmaint_scoring_queue", "Vehicles waiting to be scored")
RISK = Histogram(
    "predmaint_risk_48",
    "Champion probability of failing within 48 time steps, per assessment",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
FLEET_ALERTS = Gauge("predmaint_fleet_alert_window", "Vehicles whose latest alert is this warning window", ["window"])

MODEL = Gauge("predmaint_model_info", "The model version serving each role (value 1)", ["role", "version"])
SHADOW_AGREEMENT = Gauge("predmaint_shadow_alert_agreement", "Share of assessments where challenger and champion agree")
SHADOW_RISK_GAP = Gauge("predmaint_shadow_risk_gap", "Mean absolute difference in risk, challenger against champion")

FEATURE_PSI = Gauge("predmaint_feature_psi", "Population stability index against the training reference", ["feature"])
PREDICTION_PSI = Gauge("predmaint_prediction_psi", "Population stability index of the champion's risk output")
DRIFT_SHARE = Gauge("predmaint_drift_share", "Share of features with a significant shift")
DRIFT_DETECTED = Gauge("predmaint_drift_detected", "1 when drift is declared (a retraining candidate), else 0")
FEATURE_SHIFT = Gauge("predmaint_feature_shift_detected", "1 when only some features shifted (check the data), else 0")
DRIFT_SAMPLES = Gauge("predmaint_drift_window_rows", "Live rows in the drift window")

TWIN_PUSHES = Counter("predmaint_twin_updates_total", "Health submodels pushed to the AAS repository")
TWIN_FAILURES = Counter("predmaint_twin_failures_total", "AAS repository updates that failed and will be retried")
