# Model card: pj1-maintenance, version 2

A model card describes what a model is for, how it was evaluated and where it fails
(format inspired by Mitchell et al., *Model Cards for Model Reporting*, 2019). The tables come
from `python -m maintenance.report` (test set, 2,000 readings).

## Model details

- **What**: binary classifier, "will this machine fail?", from one sensor reading.
- **Pipeline** (scikit-learn 1.6.1): three physics-based features (process − air temperature;
  mechanical power = torque × rotational speed × 2π/60; torque × tool wear), one-hot encoding
  of the product type, standardization, then `HistGradientBoostingClassifier` (learning rate
  0.1, 100 iterations, 31 leaves: scikit-learn's defaults, chosen before looking at the test
  set). The decision threshold, **0.0404**, is stored in the MLflow model's metadata.
- **Registry**: `pj1-maintenance` version 2, alias `champion`; run `8c55c573…`, trained from
  commit `0a4d6f5` with no uncommitted change, data SHA-256 `dc6630cd…8a8e`.
- **Serialization**: skops; types trusted on load, each reviewed: `maintenance.features.add_features`
  (our code), and two scikit-learn internals that only hold data (`_RemainderColsList`, the
  list of columns left aside; `TreePredictor`, the arrays of a tree).

## Intended use

- **For**: ranking which machines to inspect first, in a workshop where a missed failure costs
  about ten times an inspection. The decision `maintenance_needed` is a recommendation to a
  technician, who decides.
- **Not for**: deciding alone to stop a line; estimating *when* a machine will fail (the model
  has no notion of time); machines or sensors other than those of the dataset.

## Data

- **AI4I 2020 Predictive Maintenance Dataset** (S. Matzka, UCI, 2020, CC BY 4.0): 10,000
  synthetic readings of a milling machine, 339 failures (3.4 %). Inputs: product type
  (L/M/H), air and process temperature (K), rotational speed (rpm), torque (N·m), tool wear
  (min).
- **Excluded on purpose**: the five failure-mode columns (TWF, HDF, PWF, OSF, RNF). They are
  recorded *because* the machine failed: using them would be a leak. Also excluded: the
  identifiers (`UDI`, `Product ID`).
- **Split**: 8,000 training readings, 2,000 test readings (stratified, seed 0); the test set
  is used once per model, after the threshold is chosen on the training set.

## Metrics

The business metric is the **cost**: 10 per missed failure, 1 per needless inspection.
Average precision summarizes the ranking quality whatever the threshold (workbookIA ch. 3).

| Test set (68 failures) | Value |
|---|---|
| Average precision | 0.879 |
| Recall | 0.853 (58/68; 95 % Wilson interval 0.75–0.92) |
| Precision | 0.773 (58/75) |
| Missed failures / needless inspections | 10 / 17 |
| Cost | 117 (no model: 680; logistic regression: 308) |
| Cross-validated cost (training set, per fold of 1,600) | 106.8 (logistic regression: 264.2) |

## Where it fails

By failure cause (the 68 test failures; a failure can have several causes):

| Cause | Detected |
|---|---|
| Heat dissipation (HDF) | 20/20 |
| Power (PWF) | 23/23 |
| Overstrain (OSF) | 18/18 |
| Tool wear (TWF) | 3/9 |
| No recorded cause | 0/4 |

The 10 missed failures are these 6 tool-wear failures and the 4 failures with no recorded cause
(no test failure is marked "random"; the 6 test readings marked "random" are not failures).
Tool-wear failures happen at a random wear between 200 and 240 min: the model sees the wear,
not the random limit. A failure without any cause gives the model nothing to learn from.

By product type: L 36/40 failures detected (12 needless inspections), M 17/21 (4), H 5/7 (1).
The numbers per group are too small to conclude that a type is served worse.

## Scores are not probabilities

| Score range | Readings | Real failure rate | Mean score |
|---|---|---|---|
| < 0.01 | 1,901 | 0.4 % | 0.000 |
| 0.01–0.04 | 24 | 8.3 % | 0.021 |
| 0.04–0.2 | 16 | 37.5 % | 0.097 |
| 0.2–0.5 | 6 | 33.3 % | 0.374 |
| 0.5–0.9 | 8 | 75.0 % | 0.707 |
| ≥ 0.9 | 45 | 97.8 % | 0.992 |

Between 0.01 and 0.2, the scores **underestimate** the risk. That is why the cost-optimal
threshold (0.04) is far below 1/(1+10) ≈ 0.09, the optimal threshold for calibrated
probabilities (workbookIA ch. 15, §15.14). The API therefore returns a `failure_score`, and
only the decision should be used. A calibration step (`CalibratedClassifierCV`) would be
needed before showing the score as a probability.

## Caveats

- Synthetic data: no drift, no faulty sensor, no missing value, no history. The engineered
  features are the very quantities the generator used to create heat, power and overstrain
  failures: the perfect detection of these causes would not carry over to real machines.
- The figures come from a single split; with 68 failures, a cost difference of about 20 or 30
  between two models is within noise (versions 2 and 3: 117 against 144 on the test set,
  106.8 against 107.8 in cross-validation).
- Retrain and re-evaluate if the machines, the sensors or the costs change; the promotion rule
  (`conf/train.yaml`) refuses a candidate whose recall falls below 0.8.
