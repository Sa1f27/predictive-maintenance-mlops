# Model card: Component X warning model

The model in service (registry `component-x-warning-model`, alias `champion`, version 1). Every figure below is
reproduced by `uv run predmaint train` and `uv run predmaint skew` on the published data.

## What it does

For each truck at its latest readout it estimates the probability that SCANIA's anonymised engine Component X needs
repair within 6, 12, 24 and 48 time steps, and from that the probability of each of SCANIA's five warning windows.
Three outputs are served together:

- **Window probabilities**, from a survival curve, so they are consistent by construction.
- **The recommended action**: the window with the lowest expected cost under SCANIA's cost matrix (a missed or late
  failure costs 200 to 500, an unnecessary or early check 7 to 10). No threshold is fitted.
- **A 90% prediction set** of windows from class-conditional split conformal prediction.

Each assessment comes with its five strongest drivers from exact TreeSHAP.

## Model

A discrete-time hazard model: LightGBM (binary objective, 500 rounds, learning rate 0.05, 63 leaves) on a
person-period layout, one row per cut point and interval it was at risk in, over the intervals 0 to 6, 6 to 12,
12 to 24 and 24 to 48 steps. A truck censored part-way through an interval is left out of that interval. It was
chosen over a Cox model, an XGBoost accelerated failure time model and a window classifier on validation cost.

## Data

[SCANIA Component X](https://doi.org/10.5878/jvb5-d390), version 3, CC BY 4.0: 23,550 training trucks with time to
repair or censoring, and 5,046 validation and 5,045 test trucks labelled with their warning window. 105 sensor
columns per readout, all cumulative counters and histograms; the features are their lifetime and recent rates, load
shape and load shifts, plus operating age, the readout count and the eight specification categories. Training
uses five random cut points per truck (seed 42); 20% of training trucks are held out for survival metrics,
calibration checks and the drift reference.

## Performance

Test cost is SCANIA's matrix summed over the 5,045 test trucks, which were scored once and never used to choose
anything. The baseline is never alerting, which is what a fleet without predictive maintenance pays.

| Metric | Value |
| --- | --- |
| Test cost (never alert: 56,100) | 41,337 |
| Saving against never alerting, 95% bootstrap interval | 26% [17%, 35%] |
| Validation cost (model selection) | 38,673 |
| C-index, training holdout | 0.770 |
| Time-dependent AUC at 6 / 12 / 24 / 48 steps | 0.834 / 0.844 / 0.853 / 0.842 |
| Integrated Brier score | 0.0229 |
| Conformal coverage on test, windows 0 to 4 (target 0.90) | 0.97 / 0.85 / 0.93 / 0.88 / 0.78 |
| Mean conformal set size (of 5 windows) | 3.37 |

An ablation retraining this model on nested feature sets saves 18% with age only, 24% with age and specification,
and 26% with all features; the gain from the sensors over age and specification is within the test interval.

## Limits

- **It is better at "at risk" than at "exactly when".** Prediction sets cover 3.4 of 5 windows on average, and
  coverage on the rarest windows is loose, with only 14 to 76 failing trucks per window to calibrate on.
- **The splits differ.** 20 of 87 monitored variables, led by histogram load rates, shift significantly between
  the training trucks and the test trucks (16 for validation). Live drift monitoring reads against this baseline.
- **Sensors are anonymised.** Drivers name a counter or histogram by number; what it physically measures is not
  published, and nothing in this project guesses it.
- **One component, one fleet.** The model says nothing about other components, other manufacturers or trucks
  outside the population SCANIA sampled.
- **Costs are SCANIA's.** A different cost structure changes the recommended actions; the decision rule takes the
  matrix as input and should be given the operator's own.

## Intended use

Decision support for maintenance planners: ranking trucks for workshop capacity and explaining why. It is not a
safety system and not a replacement for diagnostics; a truck with symptoms is inspected whatever the model says.

## Operation

- Served from an exported bundle (model, conformal thresholds, drift reference, version), with live features
  rebuilt from raw readouts by the training code; a test proves live scores equal offline ones.
- Monitored by PSI against the training holdout for every feature and for the risk output.
- Replaced only through the promotion gate: a challenger must have a lower validation cost, at least 500 shadow
  assessments on live traffic, and must not raise the share of trucks sent to the workshop by more than 5 points.
  The previous champion stays registered for rollback.
