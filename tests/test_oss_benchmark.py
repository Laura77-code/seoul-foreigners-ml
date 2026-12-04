"""Regression checks for the OSS evaluation and aggregate-only reporting."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TunedThresholdClassifierCV

from seoul_foreigners_ml.feature_sets import FAMILIES, feature_types
from seoul_foreigners_ml.oss_benchmark import scores
from seoul_foreigners_ml.team_experiments import preprocessing, validate_features


class FixedClassifier(ClassifierMixin, BaseEstimator):
    def predict(self, X):
        return np.asarray(X["prediction"])

    def decision_function(self, X):
        return np.asarray(X["score"])


def test_class_zero_metrics_use_lower_satisfaction_as_the_group_of_interest():
    y = np.array([0] * 172 + [1] * 328)
    predictions = [0] * 78 + [1] * 94 + [0] * 38 + [1] * 290
    X = pd.DataFrame({"prediction": predictions, "score": predictions})
    measured = scores(FixedClassifier(), X, y, "classification")
    assert measured["confusion_matrix"] == [[78, 94], [38, 290]]
    assert measured["lower_recall"] == 78 / 172
    assert measured["lower_precision"] == 78 / 116
    assert measured["accuracy"] == 368 / 500


def test_feature_family_union_deduplicates_controls_and_excludes_targets():
    integrated = FAMILIES["Integrated"]
    assert len(integrated) == len(set(integrated)) == 41
    assert set(integrated) == set().union(*map(set, FAMILIES.values()))
    frame = pd.DataFrame(columns=integrated)
    assert len(validate_features(frame, *feature_types(integrated))) == 41
    assert "Q11" not in integrated and "high_satisfaction" not in integrated


def test_median_is_learned_only_from_fitting_rows():
    pp = preprocessing([], [], ["age"])
    pp.fit(pd.DataFrame({"age": [20, 30, np.nan]}))
    before = pp.named_transformers_["numeric"].named_steps["impute"].statistics_.copy()
    pp.transform(pd.DataFrame({"age": [100000, np.nan]}))
    np.testing.assert_array_equal(before, [25])
    np.testing.assert_array_equal(
        pp.named_transformers_["numeric"].named_steps["impute"].statistics_, before
    )


def test_threshold_classifier_exposes_scores_for_auc():
    X = pd.DataFrame({"x": np.linspace(-2, 2, 60)})
    y = np.array([0] * 20 + [1] * 40)
    model = TunedThresholdClassifierCV(
        LogisticRegression(), cv=3, scoring="f1_macro",
        thresholds=11, response_method="decision_function"
    ).fit(X, y)
    measured = scores(model, X, y, "classification")
    assert 0 <= measured["roc_auc"] <= 1
