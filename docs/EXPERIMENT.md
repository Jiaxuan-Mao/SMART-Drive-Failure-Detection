# Two-day Backblaze smoke experiment

This is a reproducibility check on two daily Backblaze Drive Stats CSVs, dated 2025-01-01 and 2025-01-02. The raw files remain local. Backblaze [publishes the dataset and describes its daily snapshots](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).

## Data and protocol

- Input: 609,799 daily records; 12 records have `failure=1`. Each source file has 197 columns. Only ten SMART raw fields and four metadata fields enter the loader.
- Split: seed 42, 80/20 stratified by *drive*, with zero serial-number overlap. Training: 487,836 records (10 failures). Test: 121,963 records (2 failures). Test failure prevalence: 0.00164%.
- The ten original SMART raw fields were retained. Normal-state fitting used a reproducible 5,000-row sample of healthy training records. Supervised training used all 10 failure training records and 50 sampled normal records. Hyperparameters and score thresholds were fixed before looking at test results.
- The full selected test population was evaluated, without balancing. The same split and five metrics apply to every model.

Run command, with an absolute path to a local directory list:

```bash
python -m hdd_failure train \
  --dirs /path/to/two-day-dirs.txt \
  --data-kind backblaze --split grouped --seed 42 \
  --out runs/real-two-day
```

The directory list contains one directory holding the two downloaded daily CSVs. The run records source SHA-256 hashes and library versions in its ignored local `data_profile.json` and `metrics.json` files. The code run was Python 3.13.9, NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1 and joblib 1.4.2. The source SHA-256 was `80f2516d0cd948d203531a887f4e56b5f14236ef0916fecb9efd858ed2163cef` before a later output-overwrite and identifier-preservation fix; those fixes do not change model fitting or scores.

## Results

| Model | Precision | Recall | F1 | ROC-AUC | Average precision | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Engineered-SMART KNN | 0.1484% | 50% | 0.0030 | 0.7171 | 0.001449 | 1 | 673 | 1 |
| Hybrid KNN | 0.1592% | 50% | 0.0032 | 0.7158 | 0.001576 | 1 | 627 | 1 |
| Soft-voting ensemble | 0.0463% | 50% | 0.0009 | 0.8612 | 0.002345 | 1 | 2,161 | 1 |
| RBF reconstruction | 0% | 0% | 0 | 0.4918 | 0.000023 | 0 | 1,274 | 2 |
| Isolation Forest | 0% | 0% | 0 | 0.2937 | 0.000016 | 0 | 1,272 | 2 |

The hybrid model makes about **5.14 false alerts per 1,000 normal drive-days** in this small sample. Its average precision is above the 0.0000164 positive prevalence, but with only two positive test rows this is not a stable estimate of performance. The anomaly-only methods did not detect either observed failure at their pre-set thresholds.

These are same-day labels. No result here measures advance warning. The grouped split tests new drives across the same two dates, not future-date generalization. It is also too short to assess time evolution, drive-level alert episodes or differences by manufacturer.

The original internship report's near-99% F1 came from an artificially balanced dataset and a row-level random split. Because the population and split differ, those figures cannot be compared directly to this smoke test. We did not select a model or threshold based on this test set.

## Reproduction and next experiment

The input CSVs are available from Backblaze, but the exact two-file experiment needs the 2025-01-01 and 2025-01-02 snapshots. Use the hashes stored in a local run's `data_profile.json` to confirm exact data versions. For a useful model comparison, include many months of data and a substantially larger number of failure events, reserve a later time period for testing, then report precision, recall, average precision and alerts per normal drive-day on that untouched period.
