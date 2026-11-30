# Evaluation contract and limitations

## Research question

Can features learned from normal SMART snapshots complement a supervised KNN failure classifier when labels are rare? Standalone reconstruction and Isolation Forest scores test the normal-state modelling part separately. Baseline KNN uses the same engineered SMART inputs without the six anomaly features. The ensemble combines KNN, random forest and logistic regression on the hybrid feature set.

The target is `failure == 1` on the current daily snapshot. Identifier, model name, date and failure label never enter the feature matrix.

## Normal-state features

The original ten SMART inputs are retained. Missing, negative and nonfinite measurements are imputed with normal-training medians, with fixed missing indicators; an entirely missing normal feature uses zero plus its indicator. Raw values, log transforms, activation flags and row summaries retain the original prototype's feature design.

The normal-state sample is selected reproducibly from training normals. Robust scaling and PCA are fitted on that sample. KMeans chooses a fixed memory matrix. A fixed-bandwidth normalized RBF reconstruction provides a residual; Gaussian **log density differences** provide a per-observation likelihood-ratio feature. Isolation Forest supplies a third anomaly signal. Squared residual, absolute likelihood ratio and their interaction complete six anomaly features.

All fitted components remain fixed during prediction. Finite bounds are constant, not re-estimated from a prediction batch. Bad schema, invalid numeric values and model errors fail explicitly instead of producing fabricated predictions.

This RBF approximation is inspired by MSET but is not Oracle's implementation. The likelihood feature is not a sequential probability-ratio decision process: no per-drive accumulated evidence, stopping boundaries or resets are implemented.

## Splitting and class imbalance

`grouped` splits unique drives, stratified by whether they have an observed failure in the selected period, using seed 42 by default. All snapshots of a drive stay in one partition. This evaluates held-out drives over the selected dates, not future chronological performance. Stratification uses labels to allocate the partitions; it never creates predictive features.

`temporal` uses records before a supplied cutoff for training and records on/after the cutoff for testing. Drives can occur in both periods. This corresponds to the same-fleet chronological question. Report shared-drive counts for either strategy.

Only the supervised training population is undersampled, retaining every training failure row. Test rows are never class-balanced or selected by prediction outcome. No pre-split feature quantiles or globally fitted scalers are used. Hyperparameters are fixed, with no cross-validation score claimed. Any future tuning must fit all preprocessing inside each appropriate training fold.

## Interpreting scores and metrics

Metrics include precision, recall, F1, ROC-AUC, average precision, confusion counts and false alerts per 1,000 normal drive-days. Average precision is the scikit-learn ranking metric, not a trapezoidal approximation of the PR area. When the test set has only one class, both ranking metrics are reported as `null` with a reason.

The classifier threshold is `score > 0.5`. Undersampling changes the training prior, so these scores are not calibrated fleet failure probabilities. Anomaly thresholds use the 99th percentile of the normal **fitting sample**; this is an in-sample threshold choice, not a guarantee of a 1% deployment false-positive rate.

Errors are counted per daily record. Multiple alerts for one drive are not collapsed into one incident. The implementation does not measure incident-level lead time or an operational maintenance policy.

## What remains unproven

- **Early warning:** the original ten-day backtracking code only excluded pre-failure records from normal sampling. It did not build future-failure labels. A future experiment needs an explicit prediction horizon, observation coverage, right-censoring rules, a temporal gap and lead-time metrics.
- **Temporal and cross-model generalization:** the two-day grouped smoke test proves neither. Holdout design must match the intended deployment population.
- **Anomaly discrimination:** heterogeneous raw counters and zero interquartile ranges can dominate PCA. In the smoke run, PCA retained only one dimension. Inspect training-scale diagnostics and compare per-model/log-space variants using a separate validation period before choosing an alternative.
- **Calibration:** reserve independent normal validation data for thresholds and labeled validation data for classifier calibration. Do not adjust thresholds on the reported test results.
- **Large-scale operation:** parsing is chunked but fitting is in memory. No distributed execution, streaming adaptation, drift handling or resumable dataset cache is claimed.
- **Remaining useful life:** no survival or degradation model has been fitted. A classification score must not be mapped to days-to-failure or a percent health score without further evidence.

## Sources

- [Backblaze Drive Stats data and usage conditions](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)
- [Oracle MSET-SPRT concepts](https://docs.oracle.com/en/database/oracle/machine-learning/oml4sql/21/dmcon/mset-sprt.html)
- [scikit-learn common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
