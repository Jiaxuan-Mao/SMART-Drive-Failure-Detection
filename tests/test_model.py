"""Regression checks for training boundaries and stable deployed predictions."""

import importlib.util
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from hdd_failure.schema import SMART_COLUMNS


def detector_class():
    assert importlib.util.find_spec("hdd_failure.model") is not None, "model API is missing"
    from hdd_failure.model import HDDDetector

    return HDDDetector


@pytest.fixture
def training_data():
    rng = np.random.default_rng(314)
    values = rng.poisson(4, size=(80, len(SMART_COLUMNS))).astype(float)
    values[60:, :3] += 30
    values[3, 2] = np.nan
    values[7, 3] = np.inf
    return pd.DataFrame(values, columns=SMART_COLUMNS), np.r_[np.zeros(60), np.ones(20)]


@pytest.fixture
def fitted(training_data):
    X, y = training_data
    return detector_class()(n_memory_vectors=8, max_normal_samples=40).fit(X, y)


def assert_same_results(left, right):
    assert left.keys() == right.keys()
    for name in left:
        np.testing.assert_array_equal(left[name]["predictions"], right[name]["predictions"])
        np.testing.assert_allclose(left[name]["scores"], right[name]["scores"], rtol=1e-10, atol=1e-10)


def test_predict_has_finite_outputs_and_preserves_input(fitted, training_data):
    X, _ = training_data
    original = X.copy(deep=True)
    result = fitted.predict(X)
    assert {"baseline_knn", "hybrid_knn", "isolation_forest", "reconstruction", "ensemble"} == set(result)
    for output in result.values():
        assert output["predictions"].shape == (len(X),)
        assert output["scores"].shape == (len(X),)
        assert output["predictions"].dtype.kind in "iu"
        assert set(output["predictions"]) <= {0, 1}
        assert np.isfinite(output["scores"]).all()
    pd.testing.assert_frame_equal(X, original)


def test_prediction_is_batch_invariant_and_model_state_is_fixed(fitted, training_data):
    X, _ = training_data
    query = X.iloc[[4, 22, 65, 77]].copy()
    query.iloc[0, 0] = 1e15
    query.iloc[1, 5] = np.nan
    before = pickle.dumps(fitted)
    whole = fitted.predict(query)
    rows = [fitted.predict(query.iloc[[i]]) for i in range(len(query))]
    concatenated = {
        name: {field: np.concatenate([r[name][field] for r in rows]) for field in ("predictions", "scores")}
        for name in whole
    }
    assert_same_results(whole, concatenated)
    assert before == pickle.dumps(fitted), "prediction changed fitted memory or transformers"


def test_sparse_nonzero_and_all_missing_columns_remain_usable():
    X = pd.DataFrame(np.zeros((40, 10)), columns=SMART_COLUMNS)
    y = np.r_[np.zeros(30), np.ones(10)]
    X.iloc[30:, 0] = 7
    X.iloc[:, 9] = np.nan
    model = detector_class()(n_memory_vectors=4, n_neighbors=3).fit(X, y)
    query = X.iloc[[0, 30]].copy()
    result = model.predict(query)
    assert result["baseline_knn"]["scores"][1] > result["baseline_knn"]["scores"][0]
    assert result["reconstruction"]["scores"][1] > result["reconstruction"]["scores"][0]
    for value in (np.nan, np.inf, -np.inf, 1e300):
        query.iloc[0, 2] = value
        assert all(np.isfinite(r["scores"]).all() for r in model.predict(query).values())


def test_round_trip_retains_configuration_schema_and_predictions(fitted, training_data, tmp_path):
    X, _ = training_data
    path = tmp_path / "detector.joblib"
    fitted.save(path)
    restored = detector_class().load(path)
    assert restored.n_memory_vectors == 8
    assert restored.max_normal_samples == 40
    assert list(restored.feature_names_in_) == SMART_COLUMNS
    assert restored.fit_summary_ == fitted.fit_summary_
    assert_same_results(fitted.predict(X), restored.predict(X))


def test_rejects_unfitted_and_invalid_training_data(training_data):
    X, y = training_data
    model = detector_class()()
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(ValueError, match="both|class"):
        model.fit(X, np.zeros(len(X)))
    with pytest.raises(ValueError, match="0.*1|binary"):
        model.fit(X, np.full(len(X), 2))
    with pytest.raises(ValueError, match="length|aligned|rows"):
        model.fit(X, y[:-1])
    with pytest.raises(ValueError, match="aligned|index"):
        model.fit(X, pd.Series(y, index=np.arange(1, len(X) + 1)))


def test_rejects_feature_mismatch_and_nonnumeric_values(fitted, training_data):
    X, _ = training_data
    with pytest.raises(ValueError, match="columns|schema|features"):
        fitted.predict(X.drop(columns=SMART_COLUMNS[0]))
    with pytest.raises(ValueError, match="columns|schema|features"):
        fitted.predict(X.assign(extra=0))
    invalid = X.astype(object)
    invalid.iloc[0, 0] = "not a measurement"
    with pytest.raises(ValueError, match="numeric"):
        fitted.predict(invalid)
    assert_same_results(fitted.predict(X), fitted.predict(X[SMART_COLUMNS[::-1]]))


def test_normal_sample_cap_and_train_undersampling_retain_failures(training_data):
    X, y = training_data
    model = detector_class()(max_normal_samples=12, normal_per_failure=2, n_memory_vectors=4).fit(X, y)
    summary = model.fit_summary_
    assert summary["normal_rows_available"] == 60
    assert summary["anomaly_training_rows"] == 12
    assert summary["supervised_normal_rows"] == 40
    assert summary["supervised_failure_rows"] == 20
    assert summary["normal_rows_capped"] is True
    assert summary["threshold_source"] == "normal_training_sample"


def test_seed_reproduces_fitted_predictions(training_data):
    X, y = training_data
    configuration = dict(random_state=19, max_normal_samples=15, normal_per_failure=1, n_memory_vectors=4)
    first = detector_class()(**configuration).fit(X, y)
    second = detector_class()(**configuration).fit(X, y)
    assert_same_results(first.predict(X), second.predict(X))
    np.testing.assert_array_equal(first.memory_matrix_, second.memory_matrix_)


def test_failure_rows_cannot_train_anomaly_transformers_or_thresholds(training_data):
    X, y = training_data
    changed = X.copy()
    changed.loc[y == 1, :] = 1e14
    configuration = dict(max_normal_samples=20, n_memory_vectors=5)
    first = detector_class()(**configuration).fit(X, y)
    second = detector_class()(**configuration).fit(changed, y)
    np.testing.assert_array_equal(first.memory_matrix_, second.memory_matrix_)
    assert first.fit_summary_["thresholds"] == second.fit_summary_["thresholds"]
    result_first, result_second = first.predict(X), second.predict(X)
    for name in ("isolation_forest", "reconstruction"):
        assert_same_results({name: result_first[name]}, {name: result_second[name]})


def test_inference_never_refits_estimators(fitted, training_data, monkeypatch):
    X, _ = training_data
    def unexpected_fit(*args, **kwargs):
        raise AssertionError("inference attempted to fit a learned transformer")
    for estimator in (fitted.anomaly_scaler_, fitted.pca_, fitted.isolation_forest_,
                      fitted.baseline_scaler_, fitted.hybrid_scaler_, fitted.baseline_knn_,
                      fitted.hybrid_knn_, fitted.ensemble_):
        if estimator is not None:
            monkeypatch.setattr(estimator, "fit", unexpected_fit)
    fitted.predict(X.iloc[:4])


def test_save_does_not_overwrite_an_existing_artifact(fitted, tmp_path):
    path = tmp_path / "important.joblib"
    path.write_bytes(b"existing experiment")
    with pytest.raises(FileExistsError):
        fitted.save(path)
    assert path.read_bytes() == b"existing experiment"
