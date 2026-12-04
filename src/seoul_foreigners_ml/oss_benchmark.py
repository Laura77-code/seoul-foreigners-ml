"""Nested validation, class-sensitive tuning and common-controls comparisons.

Only aggregate results are serialized. Test respondents never enter search.fit().
"""
import argparse
import json
import os
from pathlib import Path
import platform
from datetime import datetime, timezone

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, recall_score,
    r2_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, KFold, StratifiedKFold, TunedThresholdClassifierCV,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR

from .feature_sets import FAMILIES, feature_types
from .team_experiments import (
    RANDOM_STATE, candidates, load_shared_data, preprocessing, validate_features,
)


def scores(model, X, y, task):
    pred = model.predict(X)
    if task == "regression":
        return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
                "mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}
    decision = model.decision_function(X)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "lower_recall": float(recall_score(y, pred, pos_label=0)),
        "lower_precision": float(precision_score(y, pred, pos_label=0, zero_division=0)),
        "high_recall": float(recall_score(y, pred, pos_label=1)),
        "roc_auc": float(roc_auc_score(y, decision)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def search_model(X, y, task, inner_folds):
    """Select parameters inside the supplied fitting sample, then tune its threshold."""
    groups = feature_types(list(X.columns))
    pipe = Pipeline([("preprocess", preprocessing(*groups)), ("model", SVR())])
    if task == "regression":
        cv = KFold(inner_folds, shuffle=True, random_state=RANDOM_STATE)
        grid = [
            {"model": [SVR()], "model__C": [1.0, 10.0, 30.0],
             "model__gamma": ["scale", 0.01], "model__epsilon": [0.1]},
            {"model": [Ridge()], "model__alpha": [1.0, 10.0, 100.0]},
            {"model": [HistGradientBoostingRegressor(random_state=RANDOM_STATE)],
             "model__max_leaf_nodes": [7, 15], "model__l2_regularization": [1.0]},
        ]
        scoring = "neg_root_mean_squared_error"
    else:
        cv = StratifiedKFold(inner_folds, shuffle=True, random_state=RANDOM_STATE)
        grid = [
            {"model": [SVC()], "model__C": [1.0, 10.0],
             "model__gamma": ["scale", 0.01], "model__class_weight": [None, "balanced"]},
            {"model": [LogisticRegression(max_iter=3000)],
             "model__C": [0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ]
        scoring = "f1_macro"
    search = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
    search.fit(X, y)
    winner = search.best_estimator_
    description = {
        "estimator": type(winner.named_steps["model"]).__name__,
        "parameters": {k: v for k, v in search.best_params_.items() if k != "model"},
        "inner_selection_score": float(search.best_score_),
    }
    if task == "classification":
        # Inner CV chooses an operating point. An outer fold estimates this entire
        # two-stage procedure, including parameter selection and threshold tuning.
        winner = TunedThresholdClassifierCV(
            winner, scoring="f1_macro", response_method="decision_function",
            thresholds=51, cv=cv, n_jobs=1,
        ).fit(X, y)
        description["threshold"] = float(winner.best_threshold_)
    return winner, description


def aggregate(rows):
    """Summaries include fold SD as descriptive variability, never as a CI."""
    return {
        key: {"mean": float(np.mean([row[key] for row in rows])),
              "fold_sd": float(np.std([row[key] for row in rows]))}
        for key in rows[0] if key != "confusion_matrix"
    }


def run(data_root, outer_folds=5, inner_folds=3):
    _, _, train, test = load_shared_data(data_root)
    features = FAMILIES["Integrated"]
    validate_features(train, *feature_types(features))
    X = train[features]
    result = {
        "protocol": {
            "seed": RANDOM_STATE, "train_rows": len(train), "test_rows": len(test),
            "outer_folds": outer_folds, "inner_folds": inner_folds,
            "selection": "RMSE regression; macro-F1 classification and threshold",
            "test_status": "Reused exploratory holdout; no new independent validation",
            "feature_count": len(features),
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "utc": datetime.now(timezone.utc).isoformat(),
        }, "tasks": {}, "ablations": [],
    }
    for task in ("regression", "classification"):
        y = train["Q11" if task == "regression" else "high_satisfaction"]
        outer = (KFold(outer_folds, shuffle=True, random_state=RANDOM_STATE)
                 if task == "regression" else
                 StratifiedKFold(outer_folds, shuffle=True, random_state=RANDOM_STATE))
        baseline_name = "SVR_RBF" if task == "regression" else "SVC_RBF"
        baseline = candidates(task, *feature_types(features))[baseline_name]
        rows, baseline_rows, choices = [], [], []
        for fold, (fit_idx, val_idx) in enumerate(outer.split(X, y), 1):
            print(f"{task}: outer fold {fold}/{outer_folds}", flush=True)
            model, choice = search_model(X.iloc[fit_idx], y.iloc[fit_idx], task, inner_folds)
            rows.append(scores(model, X.iloc[val_idx], y.iloc[val_idx], task))
            choices.append(choice)
            fixed = clone(baseline).fit(X.iloc[fit_idx], y.iloc[fit_idx])
            baseline_rows.append(scores(fixed, X.iloc[val_idx], y.iloc[val_idx], task))
        print(f"{task}: final selection on training rows", flush=True)
        final, choice = search_model(X, y, task, inner_folds)
        fixed = clone(baseline).fit(X, y)
        target = "Q11" if task == "regression" else "high_satisfaction"
        result["tasks"][task] = {
            "nested_cv": aggregate(rows), "baseline_cv": aggregate(baseline_rows),
            "outer_fold_scores": rows, "baseline_outer_fold_scores": baseline_rows,
            "outer_choices": choices, "final_choice": choice,
            "test": scores(final, test[features], test[target], task),
            "baseline_test": scores(fixed, test[features], test[target], task),
        }
    # Fixed estimators isolate the contribution of input families. Each comparison
    # uses identical folds and the same algorithm, independent of test feedback.
    for family, cols in FAMILIES.items():
        print(f"controls comparison: {family}", flush=True)
        row = {"family": family, "features": len(cols)}
        groups = feature_types(cols)
        for task in ("regression", "classification"):
            target = "Q11" if task == "regression" else "high_satisfaction"
            y = train[target]
            cv = (KFold(outer_folds, shuffle=True, random_state=RANDOM_STATE)
                  if task == "regression" else
                  StratifiedKFold(outer_folds, shuffle=True, random_state=RANDOM_STATE))
            estimator = (SVR() if task == "regression" else
                         LogisticRegression(class_weight="balanced", max_iter=3000))
            model = Pipeline([("preprocess", preprocessing(*groups)), ("model", estimator)])
            fold_scores = []
            for a, b in cv.split(train[cols], y):
                fitted = clone(model).fit(train[cols].iloc[a], y.iloc[a])
                fold_scores.append(scores(fitted, train[cols].iloc[b], y.iloc[b], task))
            row[task] = aggregate(fold_scores)
        result["ablations"].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("report/oss_benchmark.json"))
    parser.add_argument("--outer-folds", type=int, default=5, choices=[3, 5])
    parser.add_argument("--inner-folds", type=int, default=3, choices=[3, 5])
    args = parser.parse_args()
    result = run(args.data_root, args.outer_folds, args.inner_folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(f"Saved aggregate results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
