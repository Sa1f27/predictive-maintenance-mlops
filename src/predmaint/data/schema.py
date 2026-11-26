"""Column layout of the readouts: 8 counters and 6 histograms, named "<variable>_<bin>" in the raw files."""

import re

COUNTERS = ("171", "666", "427", "837", "309", "835", "370", "100")
HISTOGRAMS = {"167": 10, "272": 10, "291": 11, "158": 10, "459": 20, "397": 36}

COUNTER_COLUMNS = tuple(f"{v}_0" for v in COUNTERS)
HISTOGRAM_COLUMNS = {v: tuple(f"{v}_{i}" for i in range(n)) for v, n in HISTOGRAMS.items()}
SENSOR_COLUMNS = COUNTER_COLUMNS + tuple(c for cols in HISTOGRAM_COLUMNS.values() for c in cols)

SPEC_COLUMNS = tuple(f"Spec_{i}" for i in range(8))
SPEC_PATTERN = re.compile(r"^Cat\d+$")

# Warning windows of the test labels, in time steps before the failure (class 0 means "more than 48").
WINDOW_EDGES = (48.0, 24.0, 12.0, 6.0)
N_CLASSES = 5
