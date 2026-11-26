# Predictive maintenance on real fleet data

Predicting failures of an engine component across a fleet of SCANIA trucks: when it will fail, how sure the model
is, what the alert is worth in maintenance cost, and why it fired.

> Version 2 is being rebuilt on real fleet data. Done so far: the verified data pipeline. Next: survival models,
> cost-optimal alerts, live streaming and the dashboard.

## The data

[SCANIA Component X](https://doi.org/10.5878/jvb5-d390) (version 3, CC BY 4.0): real operational data from a fleet
of SCANIA trucks, published with the paper by Kharazian et al. in
[Scientific Data (2025)](https://doi.org/10.1038/s41597-025-04802-6).

| Split | Trucks | Readouts | Target |
| --- | --- | --- | --- |
| Train | 23,550 | 1,122,452 | Time to repair, or time observed without repair (censored) |
| Validation | 5,046 | 196,227 | Warning window before failure, 5 classes |
| Test | 5,045 | 198,140 | Warning window before failure, 5 classes |

Each readout holds 8 counters and 6 histograms (105 columns), sampled irregularly per truck. Every one of them is a
cumulative lifetime counter, so the pipeline models how fast they grow and how the load pattern shifts, not their raw
values.

## Data pipeline

```
download ──► validate ──► features
  pinned        data          per-readout features using only each truck's past,
  SHA-256       contracts     random cut points for training (as the test set was cut),
  checks        (Pandera)     survival targets and warning windows
```

- **Reproducible download.** Every file is pinned by size and SHA-256 and resumed if interrupted.
- **Data contracts.** Each table is validated before use: types, no negative counters, unique readouts, every truck
  present in all tables, no readout after the end of its observation.
- **No leakage.** Features at a readout use only earlier readouts, which a test checks directly.
- **Censoring handled honestly.** A truck still running when observation ended, less than 48 steps after a cut
  point, has an unknown warning window; it is left out of classification training rather than labelled healthy.
- **Fast.** The full dataset validates in about 10 seconds and the feature tables build in about 16 (Polars).

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync
uv run predmaint download    # about 1.65 GB, verified file by file
uv run predmaint prepare     # validate and convert to Parquet
uv run predmaint features    # build the modelling tables
```

Or run the same steps as Dagster assets with lineage: `uv run dagster dev`, then open http://localhost:3000.

Checks: `uv run pytest`, `uv run ruff check .`, `uv run mypy`.

## Licence

Code: Apache 2.0. Data: CC BY 4.0, Scania CV AB; cite Kharazian et al., Scientific Data 12, 493 (2025).
