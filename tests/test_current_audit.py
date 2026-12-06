"""Protect the frozen operating point, metric checks and aggregate-only errors."""
import numpy as np
import pandas as pd
import pytest
import json
from pathlib import Path

from seoul_foreigners_ml.current_audit import assert_reproduced, frozen_model, summarize_errors
from seoul_foreigners_ml.feature_sets import FAMILIES
from seoul_foreigners_ml.audit_report import why_tasks_differ


def test_frozen_classifier_retains_saved_cutoff_without_search():
    features = FAMILIES["Integrated"]
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.integers(1, 5, size=(60, len(features))), columns=features)
    choice = {"estimator": "SVC", "parameters": {"model__C": 1, "model__class_weight": "balanced"},
              "threshold": 1e6}
    model = frozen_model("classification", choice, features).fit(frame, np.array([0] * 20 + [1] * 40))
    np.testing.assert_array_equal(model.predict(frame), np.zeros(60, dtype=int))
    assert model.threshold == 1e6


def test_error_bands_keep_boundary_mistakes_and_regression_bias_separate():
    truth = np.array([6] * 10 + [7] * 10 + [8] * 10 + [9] * 10 + [10] * 10)
    regression = truth + np.array([2] * 10 + [1] * 10 + [0] * 10 + [-1] * 10 + [-2] * 10)
    classification = np.array([0] * 10 + [0] * 4 + [1] * 6 + [0] * 3 + [1] * 7 + [1] * 20)
    result = summarize_errors(truth, regression, classification)
    rows = result["by_true_q11_band"]
    assert sum(row["n"] for row in rows) == 50
    assert rows[1]["wrong_class_predictions"] == 6  # missed lower cases at seven
    assert rows[2]["wrong_class_predictions"] == 3  # false lower alerts at eight
    assert rows[0]["mean_prediction_error"] == 2
    assert rows[-1]["mean_prediction_error"] == -2
    assert sum(result["absolute_error_bins"].values()) == 50


def test_small_group_does_not_export_individual_prediction_via_averages():
    result = summarize_errors([0, 7, 8], [3, 7.5, 8.2], [0, 1, 1])
    assert all(set(row) == {"q11_band", "n", "suppressed"} for row in result["by_true_q11_band"])
    assert all(row["suppressed"] for row in result["by_true_q11_band"])


def test_reproduction_check_rejects_changed_operating_point_or_metrics():
    with pytest.raises(ValueError, match="confusion"):
        assert_reproduced({"confusion_matrix": [[0, 10], [0, 20]]},
                          {"confusion_matrix": [[5, 5], [0, 20]]})
    with pytest.raises(ValueError, match="rmse"):
        assert_reproduced({"rmse": 1.5}, {"rmse": 1.0})
    assert assert_reproduced({"rmse": 1.0}, {"rmse": 1.0}) == {"rmse": 0.0}


def test_unknown_saved_estimator_is_not_silently_replaced():
    with pytest.raises(ValueError, match="Unsupported"):
        frozen_model("regression", {"estimator": "Unknown", "parameters": {}}, FAMILIES["Integrated"])


def test_public_audit_is_consistent_with_the_published_models_and_error_totals():
    root = Path(__file__).resolve().parents[1]
    benchmark = json.loads((root / "report/oss_benchmark.json").read_text(encoding="utf-8"))
    audit = json.loads((root / "report/current_model_audit.json").read_text(encoding="utf-8"))
    for task in ["regression", "classification"]:
        actual = audit["tasks"][task]
        expected = benchmark["tasks"][task]
        assert actual["frozen_choice"] == expected["final_choice"]
        assert_reproduced(actual["reproduced_test_metrics"], expected["test"])
        entries = actual["permutation_importance"]
        assert {row["feature"] for row in entries} == set(FAMILIES["Integrated"])
        assert len(entries) == 41
    rows = audit["errors"]["by_true_q11_band"]
    assert sum(row["n"] for row in rows) == 500
    unsuppressed = [row for row in rows if not row["suppressed"]]
    assert sum(row["wrong_class_predictions"] for row in unsuppressed if row["actual_class"] == 0) == 54
    assert sum(row["wrong_class_predictions"] for row in unsuppressed if row["actual_class"] == 1) == 89


def test_task_explanation_does_not_force_different_first_place_features():
    shared = {"permutation_importance": [{"feature": "Q15", "importance_mean": .02}]}
    answer = why_tasks_differ({"tasks": {"regression": shared, "classification": shared}})
    assert "actually ranks first in both tasks" in answer
    assert "not causal effects" in answer
