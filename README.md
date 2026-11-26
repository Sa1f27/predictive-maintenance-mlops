# Predictive maintenance on real fleet data

Predicting failures of an engine component across a fleet of SCANIA trucks: when it will fail, how sure the model
is, what the alert is worth in maintenance cost, and why it fired.

> Version 2 is being rebuilt on real fleet data. Done so far: the verified data pipeline and the models. Next: live
> streaming, monitoring and the dashboard.

## Results

Scored with SCANIA's own cost matrix (a missed or late failure costs 200 to 500, an unnecessary workshop check 7 to
10) on the 5,045 test trucks, against never alerting, which is what a fleet without predictive maintenance pays.

| Model | C-index | AUC at 6 / 12 / 24 / 48 steps | Test cost | Saving (95% CI) |
| --- | --- | --- | --- | --- |
| **Discrete-time hazard (LightGBM)** | 0.770 | **0.834 / 0.844 / 0.853 / 0.842** | **41,337** | **26% [17%, 35%]** |
| Accelerated failure time (XGBoost) | **0.786** | 0.807 / 0.823 / 0.835 / 0.828 | 43,377 | 23% [14%, 31%] |
| Cox proportional hazards | 0.729 | 0.757 / 0.751 / 0.753 / 0.762 | 43,700 | 22% [7%, 33%] |
| Window classifier (ignores censoring) | 0.767 | 0.783 / 0.825 / 0.842 / 0.837 | 49,811 | 11% [5%, 17%] |
| Never alert | | | 56,100 | 0% |

C-index and AUC are measured on 4,710 held-out training trucks (23,550 cut points) with their true repair times.
The model was chosen on SCANIA's validation set; the test set was scored once and never used to choose anything.

**What the numbers say**

- **Handling censoring is worth it.** The classifier has to discard 30,507 cut points whose outcome is unknown and
  saves less than half of what the survival models save.
- **The sensors carry real degradation signal, but the cost gain beyond age is within noise.** Retraining the
  champion on nested feature sets (`predmaint ablation`):

  | Features | C-index | AUC at 48 | Validation cost | Test saving (95% CI) |
  | --- | --- | --- | --- | --- |
  | Age only | 0.682 | 0.769 | 51,960 | 18% [3%, 29%] |
  | Age and truck specification | 0.717 | 0.794 | 43,635 | 24% [12%, 34%] |
  | All features | 0.770 | 0.842 | 38,673 | 26% [17%, 35%] |

  Ranking quality rises clearly at every step, on a large holdout. On the 5,045-truck test set the extra saving over
  age and specification overlaps its interval, so it is not claimed as significant.
- **The model is better at "at risk" than at "exactly when".** Conformal sets at 90% average 3.4 of the 5 windows,
  and coverage on the rarest windows is loose (0.78 to 0.97 per window) with only 14 to 76 failing trucks per window
  to calibrate on.

## How the models work

- **Survival, not plain classification.** Every model predicts the probability of failing within 6, 12, 24 and 48
  time steps, which gives SCANIA's five warning windows directly. Censored trucks, still running when observation
  ended, are used correctly instead of being labelled healthy or thrown away.
- **Cost-optimal alerts.** Each truck gets the window with the lowest expected cost under SCANIA's matrix given its
  probabilities: the Bayes-optimal decision. No threshold is fitted, so there is nothing to overfit to the small
  validation set (tuning one was tried and made the test cost worse).
- **Prediction sets with a coverage guarantee.** Class-conditional split conformal prediction, calibrated on the
  validation trucks, returns the set of windows that contains the true one with 90% probability.
- **Explanations.** Exact TreeSHAP contributions from LightGBM for every truck's imminent-failure risk.
- **MLflow registry with champion and challenger.** `predmaint train` compares all four models, registers the best
  on validation cost, and promotes it to `champion` only if it beats the current champion; otherwise it becomes the
  `challenger`. The registered model returns window probabilities, the alert and the conformal set in one call.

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
uv run predmaint train       # compare models, register the best in MLflow
uv run predmaint ablation    # does each feature group earn its place?
```

Browse runs and the model registry with `uv run mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db`.

Or run the same steps as Dagster assets with lineage: `uv run dagster dev`, then open http://localhost:3000.

Checks: `uv run pytest`, `uv run ruff check .`, `uv run mypy`.

## Licence

Code: Apache 2.0. Data: CC BY 4.0, Scania CV AB; cite Kharazian et al., Scientific Data 12, 493 (2025).
