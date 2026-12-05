"""Explain frozen current configurations and aggregate their errors, without retuning.

Importance uses a refit on 1,600 original training rows and 400 training-validation
rows. Settings and cutoff were already selected using all 2,000 training rows, so
this is conditional exploratory interpretation, not independent validation.
Test rows are used only for descriptive error aggregation and reproduction checks.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import FixedThresholdClassifier, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits

from .feature_sets import FAMILIES, feature_types
from .oss_benchmark import scores
from .team_experiments import RANDOM_STATE, load_shared_data, preprocessing


SCORE_BANDS = [("0-6", 0, 6), ("7", 7, 7), ("8", 8, 8), ("9", 9, 9), ("10", 10, 10)]
MIN_GROUP_SIZE = 10


def frozen_model(task, choice, features):
    """Rebuild only the saved configuration; never search or change its cutoff."""
    regression = {"HistGradientBoostingRegressor": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                  "SVR": SVR(), "Ridge": Ridge()}
    classification = {"SVC": SVC(), "LogisticRegression": LogisticRegression(max_iter=3000)}
    estimators = regression if task == "regression" else classification
    name = choice["estimator"]
    if name not in estimators:
        raise ValueError(f"Unsupported saved {task} estimator: {name}")
    params = choice["parameters"]
    if any(not key.startswith("model__") for key in params):
        raise ValueError("Saved parameter names must start with model__")
    estimator = estimators[name].set_params(**{key[7:]: value for key, value in params.items()})
    pipeline = Pipeline([("preprocess", preprocessing(*feature_types(features))), ("model", estimator)])
    if task == "regression":
        return pipeline
    threshold = float(choice["threshold"])
    if not np.isfinite(threshold):
        raise ValueError("Saved classifier threshold must be finite")
    return FixedThresholdClassifier(pipeline, threshold=threshold, response_method="decision_function")


def summarize_errors(q11, regression_predictions, class_predictions):
    """Use predeclared score bands; suppress metrics for groups smaller than ten."""
    q11 = np.asarray(q11, dtype=float)
    reg = np.asarray(regression_predictions, dtype=float)
    pred = np.asarray(class_predictions, dtype=int)
    if not (q11.shape == reg.shape == pred.shape) or q11.ndim != 1:
        raise ValueError("Targets and both predictions must be equal-length 1D arrays")
    if not np.all(np.isfinite(q11)) or not np.all(np.isfinite(reg)):
        raise ValueError("Scores and predictions must be finite")
    if not np.all(np.isin(q11, np.arange(11))) or not np.all(np.isin(pred, [0, 1])):
        raise ValueError("Q11 must be an integer 0-10; predictions must be binary")
    labels = (q11 >= 8).astype(int)
    rows = []
    for label, lower, upper in SCORE_BANDS:
        mask = (q11 >= lower) & (q11 <= upper)
        n = int(mask.sum())
        row = {"q11_band": label, "n": n, "suppressed": n < MIN_GROUP_SIZE}
        if not row["suppressed"]:
            residual = reg[mask] - q11[mask]
            correct = int((pred[mask] == labels[mask]).sum())
            row.update({
                "actual_class": int(lower >= 8),
                "correct_class_predictions": correct,
                "wrong_class_predictions": n - correct,
                "correct_class_rate": correct / n,
                "mae": float(np.abs(residual).mean()),
                "rmse": float(np.sqrt(np.square(residual).mean())),
                "mean_prediction_error": float(residual.mean()),
            })
        rows.append(row)
    absolute = np.abs(reg - q11)
    counts = [int((absolute <= .5).sum()), int(((absolute > .5) & (absolute <= 1)).sum()),
              int(((absolute > 1) & (absolute <= 2)).sum()), int((absolute > 2).sum())]
    return {
        "by_true_q11_band": rows,
        "absolute_error_bins": dict(zip(["0_to_0.5", "over_0.5_to_1", "over_1_to_2", "over_2"], counts)),
        "median_absolute_error": float(np.median(absolute)),
        "p90_absolute_error": float(np.quantile(absolute, .9)),
        "regression_predictions_outside_0_10": int(((reg < 0) | (reg > 10)).sum()),
    }


def assert_reproduced(actual, expected, tolerance=1e-8):
    """Fail rather than silently report an audit of a numerically different model."""
    differences = {}
    for key, value in expected.items():
        if key == "confusion_matrix":
            if actual[key] != value:
                raise ValueError("Frozen model does not reproduce saved confusion counts")
        else:
            differences[key] = abs(actual[key] - value)
            if differences[key] > tolerance:
                raise ValueError(f"Frozen-model {key} differs from saved evidence by {differences[key]}")
    return differences


def environment():
    names = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "openpyxl",
             "joblib", "threadpoolctl", "nbformat"]
    return {"python": platform.python_version(), "platform": platform.system(),
            "packages": {name: importlib.metadata.version(name) for name in names}}


def run(data_root, benchmark_path, repeats=20):
    raw_evidence = benchmark_path.read_bytes()
    benchmark = json.loads(raw_evidence)
    _, _, train, test = load_shared_data(data_root)
    features = FAMILIES["Integrated"]
    fit_indices, validation_indices = train_test_split(
        np.arange(len(train)), test_size=.2, random_state=RANDOM_STATE,
        stratify=train["high_satisfaction"],
    )
    result = {
        "protocol": {
            "utc": datetime.now(timezone.utc).isoformat(), "seed": RANDOM_STATE,
            "benchmark_sha256": hashlib.sha256(raw_evidence).hexdigest(),
            "training_rows": len(train), "importance_fitting_rows": len(fit_indices),
            "importance_validation_rows": len(validation_indices), "test_rows": len(test),
            "importance_repeats": repeats, "minimum_reported_group_size": MIN_GROUP_SIZE,
            "selection_status": "All model settings and classifier cutoff frozen from saved benchmark; no search",
            "importance_status": "Conditional exploratory training-sample interpretation: settings/cutoff were selected using all 2000 training respondents, including this interpretation subset",
            "test_status": "Previously inspected holdout; descriptive error analysis only; no test-driven model changes",
            "importance_metrics": {"regression": "increase in RMSE", "classification": "decrease in macro-F1"},
            "score_bands": [name for name, _, _ in SCORE_BANDS],
            "uncertainty": "Permutation SD describes shuffle variability, not population uncertainty or a confidence interval",
        },
        "environment": environment(), "tasks": {},
    }
    final_predictions = {}
    # Limiting native threads makes this compact audit predictable on user laptops.
    with threadpool_limits(limits=1):
        for task in ("regression", "classification"):
            target = "Q11" if task == "regression" else "high_satisfaction"
            choice = benchmark["tasks"][task]["final_choice"]
            print(f"{task}: refit frozen final configuration and verify saved test metrics", flush=True)
            final = frozen_model(task, choice, features).fit(train[features], train[target])
            measured = scores(final, test[features], test[target], task)
            differences = assert_reproduced(measured, benchmark["tasks"][task]["test"])
            final_predictions[task] = final.predict(test[features])
            print(f"{task}: training-only permutation audit, {repeats} shuffles per feature", flush=True)
            interpretation_model = frozen_model(task, choice, features).fit(
                train[features].iloc[fit_indices], train[target].iloc[fit_indices])
            X_val = train[features].iloc[validation_indices]
            y_val = train[target].iloc[validation_indices]
            importance = permutation_importance(
                interpretation_model, X_val, y_val, n_repeats=repeats,
                scoring="neg_root_mean_squared_error" if task == "regression" else "f1_macro",
                random_state=RANDOM_STATE, n_jobs=1,
            )
            entries = [
                {"feature": name, "importance_mean": float(mean), "shuffle_sd": float(sd)}
                for name, mean, sd in zip(features, importance.importances_mean, importance.importances_std)
            ]
            result["tasks"][task] = {
                "frozen_choice": choice, "reproduced_test_metrics": measured,
                "absolute_metric_differences_from_saved": differences,
                "interpretation_subset_metrics": scores(interpretation_model, X_val, y_val, task),
                "permutation_importance": sorted(entries, key=lambda row: row["importance_mean"], reverse=True),
            }
    result["errors"] = summarize_errors(test["Q11"], final_predictions["regression"], final_predictions["classification"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path.cwd())
    parser.add_argument("--benchmark", type=Path, default=Path("report/oss_benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("report/current_model_audit.json"))
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("At least two permutation repeats are required")
    result = run(args.data_root, args.benchmark, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print("Saved aggregate current-model interpretation and errors; no respondent predictions exported.")


if __name__ == "__main__":
    main()
