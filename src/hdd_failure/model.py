"""Train-only SMART preprocessing, anomaly features and supervised comparisons.

This research implementation uses scikit-learn, not the Oracle ADS SDK. Its
RBF memory reconstruction and per-observation Gaussian likelihood ratio are
inspired by the original prototype; they are not a full sequential SPRT.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier, VotingClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler, StandardScaler

from .schema import SMART_COLUMNS


class HDDDetector:
    """Fit on a caller-provided training partition and predict without refitting.

    All preprocessing for anomaly features is fitted on a deterministic sample
    of normal training rows. Missing/nonfinite/negative raw readings use those
    rows' medians (zero for entirely missing columns); every input has a stable
    missing indicator. Fixed numerical caps, never batch percentiles, prevent
    overflow while retaining sparse nonzero SMART measurements.

    Supervised scores are uncalibrated probabilities after undersampling.
    Anomaly scores are uncalibrated, with larger values indicating anomalies.
    Thresholds use the 99th percentile of the normal fitting sample, so their
    operating false-positive rates must be measured on held-out data.
    """

    def __init__(self, random_state=42, n_memory_vectors=30, n_neighbors=5,
                 max_normal_samples=5000, normal_per_failure=5, n_jobs=1):
        self.random_state = random_state
        self.n_memory_vectors = n_memory_vectors
        self.n_neighbors = n_neighbors
        self.max_normal_samples = max_normal_samples
        self.normal_per_failure = normal_per_failure
        self.n_jobs = n_jobs

    def _validate_parameters(self):
        for name in ("n_memory_vectors", "n_neighbors", "max_normal_samples", "normal_per_failure"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_normal_samples < 2:
            raise ValueError("max_normal_samples must be at least 2")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, (int, np.integer)):
            raise ValueError("random_state must be an integer for reproducibility")
        if not 0 <= self.random_state < 2**32:
            raise ValueError("random_state must be between 0 and 2**32 - 1")
        if isinstance(self.n_jobs, bool) or not isinstance(self.n_jobs, (int, np.integer)) or self.n_jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer")

    @staticmethod
    def _raw_values(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame with the ten raw SMART columns")
        if X.columns.has_duplicates or set(X.columns) != set(SMART_COLUMNS):
            missing = sorted(set(SMART_COLUMNS) - set(X.columns))
            extra = sorted(set(X.columns) - set(SMART_COLUMNS), key=str)
            raise ValueError(f"SMART schema mismatch: missing columns={missing}, extra columns={extra}; "
                             "insert absent SMART columns as NaN before prediction")
        if len(X) == 0:
            raise ValueError("X must contain at least one row")
        try:
            values = X.loc[:, SMART_COLUMNS].apply(pd.to_numeric, errors="raise").to_numpy(
                dtype=float, na_value=np.nan, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("SMART features must be numeric or missing") from exc
        values[~np.isfinite(values) | (values < 0)] = np.nan
        return np.minimum(values, 1e15)

    def _engineer(self, raw):
        missing = np.isnan(raw)
        values = np.where(missing, self.imputation_medians_, raw)
        positive = (values > 0).astype(float)
        total = values.sum(axis=1)
        mean = values.mean(axis=1)
        std = values.std(axis=1, ddof=1)
        maximum, minimum = values.max(axis=1), values.min(axis=1)
        summaries = np.column_stack([
            total, positive.sum(axis=1), maximum, minimum, mean, std,
            np.divide(maximum, total, out=np.zeros_like(total), where=total > 0),
            positive.mean(axis=1), maximum - minimum,
            np.divide(std, mean, out=np.zeros_like(mean), where=mean > 0),
        ])
        return np.column_stack([values, np.log1p(values), positive, missing.astype(float), summaries])

    @staticmethod
    def _bounded(values):
        if not np.isfinite(values).all():
            raise ValueError("Feature transformation produced nonfinite values")
        return np.clip(values, -1e12, 1e12)

    def _project(self, features):
        scaled = self._bounded(self.anomaly_scaler_.transform(features))
        return self._bounded(self.pca_.transform(scaled)) if self.pca_ is not None else scaled

    def _residuals(self, projected):
        """Numerically stable, fixed-bandwidth RBF reconstruction in bounded chunks."""
        residuals = np.empty(len(projected))
        for start in range(0, len(projected), 2048):
            block = projected[start:start + 2048]
            distances_squared = cdist(block, self.memory_matrix_, metric="sqeuclidean")
            log_weights = -distances_squared / (2 * self.kernel_bandwidth_**2)
            log_weights -= log_weights.max(axis=1, keepdims=True)
            weights = np.exp(log_weights)
            weights /= weights.sum(axis=1, keepdims=True)
            estimates = weights @ self.memory_matrix_
            residuals[start:start + len(block)] = np.linalg.norm(block - estimates, axis=1)
        return residuals

    def _anomaly_features(self, features):
        projected = self._project(features)
        residuals = self._residuals(projected)
        sigma, mu = self.residual_std_, self.residual_median_
        # Log densities avoid underflow from dividing two near-zero PDFs.
        log_ratio = norm.logpdf(residuals, mu + 3 * sigma, 2 * sigma) - norm.logpdf(residuals, mu, sigma)
        log_ratio = np.clip(log_ratio, -1e12, 1e12)
        isolation = -self.isolation_forest_.score_samples(projected)
        extra = self._bounded(np.column_stack([
            residuals, log_ratio, isolation, residuals**2,
            np.abs(log_ratio), residuals * log_ratio,
        ]))
        return extra, residuals, isolation

    def _knn(self, count):
        return KNeighborsClassifier(n_neighbors=min(self.n_neighbors, count), weights="distance",
                                    metric="manhattan", algorithm="brute", n_jobs=self.n_jobs)

    def fit(self, X, y):
        """Learn from X/y only; the caller is responsible for disk-aware splitting."""
        self.is_fitted_ = False
        self._validate_parameters()
        raw = self._raw_values(X)
        if isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError("X and y indexes must be aligned")
        try:
            labels = np.asarray(y, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("y must contain binary 0/1 labels") from exc
        if labels.ndim != 1 or len(labels) != len(raw):
            raise ValueError("y must be one-dimensional with the same length as X rows")
        if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
            raise ValueError("y must contain binary 0/1 labels")
        if len(np.unique(labels)) != 2:
            raise ValueError("training data must contain both classes (normal=0 and failure=1)")
        labels = labels.astype(int)
        normal_rows, failures = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
        if len(normal_rows) < 2:
            raise ValueError("at least two normal training rows are required")
        rng = np.random.default_rng(self.random_state)
        anomaly_rows = np.sort(rng.choice(normal_rows, min(len(normal_rows), self.max_normal_samples), replace=False))
        normal_raw = raw[anomaly_rows]
        self.imputation_medians_ = np.array([
            np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0
            for column in normal_raw.T
        ])
        self.feature_names_in_ = np.asarray(SMART_COLUMNS, dtype=object)
        normal_features = self._engineer(normal_raw)
        self.anomaly_scaler_ = RobustScaler().fit(normal_features)
        scaled = self._bounded(self.anomaly_scaler_.transform(normal_features))
        self.pca_ = None
        if np.any(np.var(scaled, axis=0) > 0):
            self.pca_ = PCA(n_components=0.95, svd_solver="full", random_state=self.random_state).fit(scaled)
        projected = self._project(normal_features)
        self.isolation_forest_ = IsolationForest(n_estimators=100, contamination="auto",
                                                random_state=self.random_state, n_jobs=self.n_jobs).fit(projected)
        clusters = min(self.n_memory_vectors, len(np.unique(projected, axis=0)))
        self.memory_matrix_ = KMeans(n_clusters=clusters, n_init=10, random_state=self.random_state).fit(projected).cluster_centers_
        separations = pdist(self.memory_matrix_)
        positive_separations = separations[separations > 0]
        self.kernel_bandwidth_ = float(max(np.median(positive_separations), 1e-6)) if len(positive_separations) else 1.0
        normal_residuals = self._residuals(projected)
        self.residual_median_ = float(np.median(normal_residuals))
        self.residual_std_ = float(max(np.std(normal_residuals), 1e-6))
        self.thresholds_ = {
            "reconstruction": float(np.quantile(normal_residuals, 0.99)),
            "isolation_forest": float(np.quantile(-self.isolation_forest_.score_samples(projected), 0.99)),
        }

        normal_count = min(len(normal_rows), len(failures) * self.normal_per_failure)
        chosen_normals = rng.choice(normal_rows, normal_count, replace=False)
        supervised_rows = np.sort(np.concatenate([chosen_normals, failures]))
        features = self._engineer(raw[supervised_rows])
        training_labels = labels[supervised_rows]
        self.baseline_scaler_ = StandardScaler().fit(features)
        baseline = self._bounded(self.baseline_scaler_.transform(features))
        self.baseline_knn_ = self._knn(len(features)).fit(baseline, training_labels)
        extra, _, _ = self._anomaly_features(features)
        hybrid_features = np.column_stack([features, extra])
        self.hybrid_scaler_ = StandardScaler().fit(hybrid_features)
        hybrid = self._bounded(self.hybrid_scaler_.transform(hybrid_features))
        self.hybrid_knn_ = self._knn(len(features)).fit(hybrid, training_labels)
        self.ensemble_ = VotingClassifier(estimators=[
            ("knn", self._knn(len(features))),
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced",
                                          random_state=self.random_state, n_jobs=self.n_jobs)),
            ("lr", LogisticRegression(class_weight="balanced", random_state=self.random_state,
                                      solver="liblinear", max_iter=1000)),
        ], voting="soft", n_jobs=self.n_jobs).fit(hybrid, training_labels)
        self.fit_summary_ = {
            "training_rows": int(len(raw)), "normal_rows_available": int(len(normal_rows)),
            "anomaly_training_rows": int(len(anomaly_rows)),
            "max_normal_samples": int(self.max_normal_samples),
            "normal_rows_capped": bool(len(normal_rows) > len(anomaly_rows)),
            "supervised_normal_rows": int(normal_count), "supervised_failure_rows": int(len(failures)),
            "supervised_rows": int(len(supervised_rows)), "random_state": int(self.random_state),
            "memory_vectors": int(clusters), "anomaly_dimensions": int(projected.shape[1]),
            "thresholds": self.thresholds_.copy(), "threshold_quantile": 0.99,
            "threshold_source": "normal_training_sample", "threshold_calibration": "in_sample",
            "all_missing_normal_features": [name for name, column in zip(SMART_COLUMNS, normal_raw.T)
                                            if not np.isfinite(column).any()],
            "raw_numeric_cap": 1e15, "transformed_numeric_cap": 1e12,
            "scores_calibrated": False,
        }
        self.is_fitted_ = True
        return self

    def _require_fitted(self):
        if not getattr(self, "is_fitted_", False):
            raise NotFittedError("Call HDDDetector.fit on training data before prediction or saving")

    @staticmethod
    def _result(scores, threshold):
        if not np.isfinite(scores).all():
            raise ValueError("Model produced nonfinite scores; prediction has been stopped")
        return {"predictions": (scores > threshold).astype(int), "scores": scores}

    def predict(self, X):
        """Return five models' predictions/scores without changing fitted state."""
        self._require_fitted()
        features = self._engineer(self._raw_values(X))
        baseline = self._bounded(self.baseline_scaler_.transform(features))
        extra, residuals, isolation = self._anomaly_features(features)
        hybrid = self._bounded(self.hybrid_scaler_.transform(np.column_stack([features, extra])))
        return {
            "baseline_knn": self._result(self.baseline_knn_.predict_proba(baseline)[:, 1], 0.5),
            "hybrid_knn": self._result(self.hybrid_knn_.predict_proba(hybrid)[:, 1], 0.5),
            "ensemble": self._result(self.ensemble_.predict_proba(hybrid)[:, 1], 0.5),
            "reconstruction": self._result(residuals, self.thresholds_["reconstruction"]),
            "isolation_forest": self._result(isolation, self.thresholds_["isolation_forest"]),
        }

    def save(self, path):
        """Serialize the complete fitted detector. Only load files you trust."""
        self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            joblib.dump(self, stream)
        return path

    @classmethod
    def load(cls, path):
        """Load a trusted joblib artifact; deserialization can execute code."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("Artifact is not an HDDDetector")
        model._require_fitted()
        if list(model.feature_names_in_) != SMART_COLUMNS:
            raise ValueError("Saved SMART feature schema does not match this package")
        return model
