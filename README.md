# SMART Hard Drive Failure Detection

A reproducible Python research project investigating whether normal-state anomaly features improve hard-drive failure classification. The pipeline combines SMART telemetry, an RBF memory reconstruction model inspired by MSET, a Gaussian likelihood-ratio feature, Isolation Forest, and KNN.

The original research question was how to reduce dependence on scarce failure labels. This release compares the hybrid classifier with standalone anomaly models and a KNN baseline on the **same held-out drives**.

**Scope:** this is a local research implementation, not an Oracle ADS SDK integration. Its target is the observed `failure` flag **on the snapshot day**. It does not establish advance warning, remaining useful life, or production readiness. The likelihood-ratio feature is per observation, not a complete sequential SPRT.

[中文说明](docs/REVIEW_ZH.md) · [Method and limitations](docs/METHODOLOGY.md) · [Reproducible experiment](docs/EXPERIMENT.md)

## Pipeline

```mermaid
flowchart LR
    A[Daily SMART CSVs] --> B[Validate schema and drive-day records]
    B --> C[Split by drive or date]
    C --> D[Normal training sample]
    D --> E[Imputation, scaling, PCA]
    E --> F[RBF memory and Isolation Forest]
    C --> G[Training-only class sampling]
    F --> H[Six anomaly features]
    G --> I[SMART features]
    H --> J[Hybrid KNN and ensemble]
    I --> J
    C --> K[Untouched test population]
    J --> L[Precision, recall, AP and false alarms]
    K --> L
```

## What is implemented

- Deterministic, chunked CSV ingestion with missing-value counts, conflicting drive-day checks, input hashes and an explicit memory limit.
- Grouped splitting by `serial_number`; optional chronological splitting for a separate evaluation question.
- Training-only imputation, stable missing indicators, scaling, PCA and normal-state model fitting.
- Five comparisons: engineered-SMART KNN, hybrid KNN, a KNN/RF/logistic-regression ensemble, reconstruction anomaly detection and Isolation Forest.
- Reproducible undersampling **only for supervised training**; no test-set balancing.
- Batch-invariant inference, complete model serialization, unlabeled-CSV prediction and output protection.
- A synthetic runnable demo, regression tests, and a documented real-data smoke experiment.

## Quick start

Requires Python **3.11 or newer**. From this repository:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python -m hdd_failure demo --out runs/demo --seed 42
```

The demo generates artificial data locally. Its results verify the workflow and **must not be reported as real failure-prediction performance**. Each run needs a new output directory to preserve previous experiments.

## Use Backblaze data

Download daily CSVs from the [Backblaze Drive Stats dataset](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data). Raw data are not stored in this repository.

Create a directory list, for example `examples/data_dirs.txt`:

```text
../data/data_Q1_2025
```

Paths in the list are relative to **that list file**, not the terminal working directory. Each daily CSV must include `date`, `serial_number`, `model`, `failure` and at least one recognized SMART column. Dates must be `YYYY-MM-DD`. Absent SMART columns remain missing until the fitted model imputes them.

The ten raw SMART inputs are `5, 9, 187, 188, 193, 194, 197, 198, 241, 242`, named `smart_<id>_raw`. Attribute availability and interpretation vary across drive models; missing readings are not evidence of zero risk.

```bash
python -m hdd_failure train \
  --dirs examples/data_dirs.txt \
  --data-kind backblaze \
  --split grouped \
  --seed 42 \
  --out runs/backblaze-grouped
```

For a smaller, explicit smoke-test scope, add `--max-files 2`. For a single drive model, add `--target-model 'ST12000NM0008'`. The same filter applies to normal and failure rows. A grouped evaluation needs at least two observed failure drives and two non-failure drives; more are needed for meaningful estimates.

For a chronological experiment on the same fleet:

```bash
python -m hdd_failure train \
  --dirs examples/data_dirs.txt \
  --split temporal --cutoff 2025-02-01 \
  --data-kind backblaze \
  --out runs/backblaze-temporal
```

Grouped evaluation isolates drives but may span the same dates. Temporal evaluation separates dates but may contain the same drives. Neither should be described as satisfying both forms of separation.

### Outputs

| File | Contents |
|---|---|
| `data_profile.json` | Input hashes, selected rows, schemas, missingness and class prevalence |
| `metrics.json` | Split, configuration, dependency versions, source hash and five-model metrics |
| `model.joblib` | Complete fitted model, transformations and input schema |
| `test_predictions.csv` | Held-out identifiers, true labels and predictions |
| `curves.png` | Precision-recall and ROC curves when both test classes exist |

Run artifacts remain under ignored `runs/`; they can contain original identifiers or learned data representations.

### Predict new snapshots

```bash
python -m hdd_failure predict \
  --model runs/backblaze-grouped/model.joblib \
  --trust-model \
  --input data/new_snapshots.csv \
  --out runs/new_predictions.csv
```

The input does not need a `failure` label. Load only a model you trust: joblib/pickle deserialization can execute code. Classifier scores after undersampling are **not calibrated fleet failure probabilities**; anomaly scores are not probabilities at all.

## Real-data smoke experiment

The included [experiment report](docs/EXPERIMENT.md) uses two daily files, January 1–2, 2025: **609,799 snapshots and 12 failure rows**. A grouped 80/20 split produced **121,963 test rows, two failure rows and zero overlapping drives**.

| Model | Precision | Recall | False positives | Average precision |
|---|---:|---:|---:|---:|
| Engineered-SMART KNN | 0.1484% | 50% | 673 | 0.001449 |
| Hybrid KNN | 0.1592% | 50% | 627 | 0.001576 |
| Soft-voting ensemble | 0.0463% | 50% | 2,161 | 0.002345 |
| Reconstruction | 0% | 0% | 1,274 | 0.000023 |
| Isolation Forest | 0% | 0% | 1,272 | 0.000016 |

These are smoke-test results, **not a reliable model ranking**: there are only two positive test examples. They expose substantial false-alarm volume under the actual rare-failure distribution. Earlier scores from an artificially balanced, row-randomized experiment are not comparable and are not used as evidence for this release.

## Resource limits and research gaps

CSV parsing is chunked, but the selected data and splits are held in memory. The default two-million-row guard raises an error rather than silently truncating the dataset. Filter a model or select a smaller date range before increasing `--max-rows`.

The normal-model sample is capped at 5,000 rows by default and recorded in the run. The supervised default retains all training failure rows and samples up to five normal rows per failure. Fixed hyperparameters are deliberately not selected on the test set.

Next research priorities are a larger date-separated evaluation, model-specific feature semantics, normal-score calibration on independent validation data, and future-window labels with censoring-aware evaluation. See [the methodology](docs/METHODOLOGY.md) before interpreting any score as an operational alert.

## Project layout

```text
src/hdd_failure/
  data.py          # Input validation and evaluation splits
  schema.py        # SMART input contract
  model.py         # Fitted transformations and five model comparisons
  evaluation.py    # Metrics and plots
  cli.py           # train, demo and predict
tests/             # Data, model, metric and CLI regressions
docs/              # Methodology, review and source-backed experiment evidence
examples/          # Local data-directory configuration example
```

## Attribution and provenance

Research and original prototype: Jiaxuan Mao. The release preserves the original hybrid modelling idea while correcting evaluation and software reliability issues. Backblaze is the source of the real-data experiment; its [data-use conditions](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) apply.

Oracle's [MSET-SPRT documentation](https://docs.oracle.com/en/database/oracle/machine-learning/oml4sql/21/dmcon/mset-sprt.html) is a conceptual reference. Oracle is not a dependency, sponsor or validated implementation provider for this repository.

Original internship reports, third-party reference papers, raw datasets and notebook output archives are not redistributed. No new software license is assigned by this cleanup; clarify reuse rights before redistributing the code.
