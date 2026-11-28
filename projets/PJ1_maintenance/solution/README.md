# trivision-maintenance

Predict which milling machines are about to fail, and serve that prediction to the workshop
through an API, from data checks to deployment on a self-hosted server (homelab).

> Project PJ1 of [WorkbookProdIA](https://github.com/cemah2/workbookprodia): the reference
> solution. Every figure below is a real measurement, made on the machine that generated the
> workbook (2 vCPU, 8 GiB, no GPU), where the homelab's `services` VM was replaced by a local
> MLflow server, a local registry and Docker Compose. On the homelab, scores and decisions are
> identical; latencies and throughputs depend on the CPU.

## The problem

TriVision runs milling machines. A failure stops the line and costs about **ten times** more
than an inspection that finds nothing. Each machine reports five sensor values (air and
process temperature, rotational speed, torque, tool wear). The question: from one reading,
should we send a technician **now**?

Two mistakes are possible: a **missed failure** (cost 10) and a **needless inspection**
(cost 1). The model is judged on the total cost of its decisions, not on its accuracy: a model
that never predicts a failure is 96.6 % accurate, and costs 680 on the test set.

## The data

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI, CC BY 4.0): 10,000 synthetic readings of a milling machine. What exploring it showed:

- **339 failures (3.4 %)**: a strongly imbalanced problem.
- **Product types L / M / H: 60.0 / 30.0 / 10.0 %** (6,000 / 2,997 / 1,003 readings), whereas
  the dataset's documentation announces 50 / 30 / 20 %. The documentation also announces 51
  tool-wear failures and 5 random failures; the file has 46 and 19.
- **Five failure-mode columns** (tool wear, heat dissipation, power, overstrain, random) are
  recorded *because* the machine failed: they are excluded from the inputs (a leak), and a test
  checks it. 9 failures have no recorded mode; 18 readings have a mode (always "random") but no
  failure.
- The CSV starts with a **byte order mark** (BOM): Python's `csv` module reads the first column
  as `\ufeffUDI`. pandas drops it; the loader says `encoding="utf-8-sig"` explicitly.
- Sensor ranges in the file: air 295.3–304.5 K, process 305.7–313.8 K, speed 1,168–2,886 rpm,
  torque 3.8–76.6 N·m, tool wear 0–253 min. The validation bounds are **physical** and wider
  (250–350 K, 0–5,000 rpm, 0–200 N·m, 0–500 min; each justified in `schema.py`): a value
  outside them is a broken sensor, not an unusual machine.

## Results

Test set: 2,000 readings put aside once (stratified), 68 failures. The decision threshold is
chosen by 5-fold cross-validation **on the training set**, to minimize the cost.

| Model | Average precision | Threshold | Recall | Precision | Missed | Needless | **Cost** |
|---|---|---|---|---|---|---|---|
| Never predict a failure | — | — | 0 | — | 68 | 0 | **680** |
| Logistic regression (baseline) | 0.456 | 0.758 | 0.706 | 0.308 | 20 | 108 | **308** |
| **Gradient boosting (served)** | **0.879** | **0.040** | **0.853** | **0.773** | **10** | **17** | **117** |

- The served model detects 58 failures out of 68 and sends 17 needless inspections: the cost
  falls from 680 (no model) and 308 (baseline) to **117**.
- With 68 failures, the recall is known roughly: its 95 % interval (Wilson) is **0.75–0.92**.
- The 10 missed failures: 6 tool-wear failures and the 4 failures with no recorded cause.
  Heat dissipation, power and overstrain failures are all detected (see the model card).
- Serving: **p50 8.2 ms, p99 12.9 ms** per request (300 sequential requests, median of three
  runs); **151 requests/s** with 16 simultaneous users (mean 99 ms, p99 200 ms, no error);
  271 MiB of RAM for two worker processes. Little's law: 16 users / 0.099 s ≈ 162
  requests/s, close to the measured 151: the two workers are saturated (the load generator
  shared the same 2 vCPU), and more users would only wait longer.
- Training/serving consistency: replaying the test set against the deployed API gives exactly
  the offline figures (10 missed, 17 needless, cost 117).

Details, limits and intended use: [MODEL_CARD.md](MODEL_CARD.md).

## How it works

```mermaid
flowchart LR
    D[("UCI archive<br/>ai4i2020.csv")] -->|download + SHA-256| V["validate<br/>(pandera)"]
    V --> T["train<br/>pipeline + threshold"]
    T -->|params, metrics, tags,<br/>model + threshold| M[("MLflow<br/>tracking + registry")]
    M -->|"alias candidate → champion<br/>(promote: rules)"| E["export<br/>model/"]
    E --> B["docker build<br/>(model inside)"]
    B -->|push| R[("private registry<br/>services VM")]
    R -->|"docker compose up<br/>(API_TAG=v2)"| A["API<br/>FastAPI, 2 workers"]
```

- **One source of truth for the input rules** (`schema.py`): pandera checks the training data
  and pydantic checks the API requests with the same bounds and the same product types.
- **The whole chain is the model**: features, encoding and classifier form one scikit-learn
  pipeline, saved with skops (no pickle: only three reviewed types are trusted on load). The
  threshold travels with it, in the MLflow model's metadata.
- **Every run is traceable**: data hash, git commit, uncommitted changes, library versions.
- **Promotion is a rule, not a click**: a candidate becomes champion only if it was trained
  from committed code, reaches a test recall of 0.8, and has a lower **cross-validated** cost
  than the current champion. Models are compared on validation folds, never on the test set,
  which only evaluates each model once.
- **One image per model version** (`v2` serves model version 2): a rollback is a tag change.

## Use the API

```text
$ curl -s 127.0.0.1:8010/health
{"status":"ok","model_version":"pj1-maintenance/2","threshold":0.04040426168267358}

$ curl -s -X POST 127.0.0.1:8010/predict -H 'Content-Type: application/json' -d '{"readings": [
  {"type": "M", "air_temperature_k": 298.1, "process_temperature_k": 308.6,
   "rotational_speed_rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 0},
  {"type": "L", "air_temperature_k": 302.0, "process_temperature_k": 310.5,
   "rotational_speed_rpm": 1400, "torque_nm": 60.0, "tool_wear_min": 220}]}' | python3 -m json.tool
{
    "predictions": [
        {
            "failure_score": 2.937126646893718e-05,
            "maintenance_needed": false
        },
        {
            "failure_score": 0.9998401751227901,
            "maintenance_needed": true
        }
    ],
    "threshold": 0.04040426168267358,
    "model_version": "pj1-maintenance/2"
}
```

Up to 1,000 readings per request. An invalid reading gets a `422` that lists every problem;
for `{"type": "X", ..., "torque_nm": "42.8", "tool_wear_min": -3}`, three of them:
`Input should be 'L', 'M' or 'H'`, `Input should be a valid number` (a string is refused) and
`Input should be greater than or equal to 0`. The interactive documentation is at `/docs`.
`failure_score` is not a calibrated probability: only the decision `maintenance_needed` should
be used.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/), Docker, and for the full cycle an MLflow
server and a private Docker registry (here, on the `services` VM of the homelab).

```bash
git clone https://github.com/<you>/trivision-maintenance && cd trivision-maintenance
uv sync --locked                       # Python 3.13 and the exact versions of uv.lock
uv run pytest                          # 34 tests, about 2 s, no download

# Without any server: train and write a model folder (downloads 0.5 MB, checks its hash)
uv run python -m maintenance.train --local model

# Full cycle, with MLFLOW_TRACKING_URI pointing to the MLflow server, code committed
uv run python -m maintenance.train --kind logreg   # the baseline (never promoted: recall 0.71)
uv run python -m maintenance.train                 # gradient boosting -> alias candidate
uv run python -m maintenance.promote               # candidate -> champion, if the rules hold
uv run python -m maintenance.export                # champion -> model/ (+ version.json)
uv run python -m maintenance.report                # the tables of MODEL_CARD.md

docker build -t localhost:5000/trivision-maintenance:v2 .
docker push localhost:5000/trivision-maintenance:v2
# on the server: compose.yaml and a .env with API_TAG=v2
docker compose up -d --wait && docker compose ps
uv run python -m maintenance.check_serving --url http://127.0.0.1:8010
```

Real output of the training and promotion of the three runs of this repository (the third
one was trained with 200 iterations instead of 100, before committing that change):

```text
logreg: threshold 0.758, ..., cost 308 (20 missed, 108 needless, out of 68 failures); cross-validated cost 264.2 per fold
version 1 NOT promoted:
  - test recall 0.706 < 0.8
hgb: threshold 0.040, ..., cost 117 (10 missed, 17 needless, out of 68 failures); cross-validated cost 106.8 per fold
version 2 promoted: pj1-maintenance@champion
hgb: threshold 0.010, ..., cost 144 (13 missed, 14 needless, out of 68 failures); cross-validated cost 107.8 per fold
version 3 NOT promoted:
  - trained from uncommitted code (git_dirty is not false)
  - cross-validated cost 107.8 is not lower than the champion's 106.8 (version 2)
```

The cross-validated costs are per validation fold (1,600 readings). Versions 2 and 3 are
almost equal on the folds (106.8 against 107.8) although their test costs differ by 27: with
68 test failures, such a gap is mostly noise, which is why the test set does not choose.

**Rollback**: set `API_TAG` back to the previous tag in `.env`, then `docker compose up -d`
(4 s until the API answers again, measured).

**CI** (`.github/workflows/ci.yml`): on each push, `uv sync --locked`, ruff, the tests; then a
real model is trained without MLflow, baked into the image, and the container must answer
`/health` and `/predict`.

**Image**: 694 MB on disk, 159 MB compressed, user 10001, neither MLflow, pandera nor the dev
tools. Trivy (HIGH and CRITICAL, fixable only) flagged the copies of urllib3 and msgpack that
`pip` carries in the base image: `pip` is removed in the final stage (this hides them from the
final file system but does not shrink the image: the base layers still hold them). One HIGH
vulnerability remains, in Debian's `libzstd1`, fixed by rebuilding on a fresh
`python:3.13-slim` (`docker build --pull`).

## Project layout

```text
conf/train.yaml          the training configuration (costs, model, promotion rule)
src/maintenance/
  data.py                download + SHA-256 check, load, stratified split
  schema.py              the input rules, shared by pandera (training) and pydantic (API)
  features.py            physics-based features (temperature gap, power, strain)
  model.py               pipeline, cost, threshold tuning, evaluation
  train.py               one run: data → model → MLflow (or --local)
  promote.py, export.py  the registry: rules for champion, export by version number
  api.py                 FastAPI: /health, /predict
  bench.py, check_serving.py, report.py   latency, consistency, model card tables
tests/                   34 tests (synthetic data, no network)
Dockerfile, compose.yaml, locustfile.py
```

## Limits

- **Synthetic data.** AI4I 2020 is a synthetic dataset built to resemble real machines. The
  figures say the pipeline works, not what it would earn in a real workshop.
- **Features that mirror the generator.** The dataset's documentation gives the rules that
  produced the failures (a temperature gap below 8.6 K, a power out of range, torque × wear
  above a limit); the engineered features are exactly these quantities, which explains the
  perfect detection of three causes. On real machines, the rules are unknown and the gain
  would be smaller.
- **One reading at a time.** The model ignores the history of a machine (a slow drift, a
  sensor that degrades): a real system would add time-window features.
- **Few failures to evaluate** (68 in the test set): the recall is known within about ±0.08,
  and two models whose test costs differ by 20 or 30 may be equivalent.
- **Uncalibrated scores.** The best threshold for calibrated probabilities would be
  1/(1+10) ≈ 0.09; the tuned threshold is 0.04 because the scores underestimate the risk
  between 0.01 and 0.2 (see the model card).
- **No monitoring yet.** Nothing watches the input distribution or the real failure rate after
  deployment (planned: P12).
- **Measured on 2 vCPU**, with the load generator on the same cores: the throughput on the
  homelab's `services` VM (4 vCPU) should be higher.

## Data and licence

AI4I 2020 Predictive Maintenance Dataset, S. Matzka, UCI Machine Learning Repository, 2020,
[doi:10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data are downloaded, never
committed.
