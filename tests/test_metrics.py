import numpy as np
import pytest
from hdd_failure import evaluation


def test_metrics_include_false_alarm_rate_and_actual_prevalence():
    result = evaluation.compute_metrics([0, 0, 0, 1], [0, 1, 0, 1], [0.1, 0.8, 0.2, 0.9])
    assert result["precision"] == 0.5
    assert result["recall"] == 1
    assert result["false_positive_rate"] == pytest.approx(1 / 3)
    assert result["prevalence"] == 0.25
    assert result["average_precision"] == 1
    assert result["confusion_matrix"] == [[2, 1], [0, 1]]


def test_single_class_test_set_has_explicit_undefined_auc():
    result = evaluation.compute_metrics([0, 0], [0, 0], [0.1, 0.2])
    assert result["roc_auc"] is None
    assert result["average_precision"] is None
    assert result["confusion_matrix"] == [[2, 0], [0, 0]]


def test_invalid_scores_raise_instead_of_producing_a_report():
    with pytest.raises(ValueError, match="finite"):
        evaluation.compute_metrics([0, 1], [0, 1], [np.nan, 1])
