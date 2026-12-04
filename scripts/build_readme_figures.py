"""Render the project README's figures from aggregate results, without survey data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(results, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    classifier = results["tasks"]["classification"]["test"]
    matrix = np.asarray(classifier["confusion_matrix"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    ax = axes[0]
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 1.6)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Lower", "High"],
           yticklabels=["Lower (172)", "High (328)"], xlabel="Predicted group",
           ylabel="Actual group", title="Final classifier: confusion matrix")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center", fontsize=21, color="#102a43")
    labels = ["Lower recall", "Lower precision", "High recall", "Accuracy", "ROC-AUC"]
    keys = ["lower_recall", "lower_precision", "high_recall", "accuracy", "roc_auc"]
    values = [classifier[k] for k in keys]
    ax = axes[1]
    bars = ax.barh(labels, values, color=["#0f766e", "#b45309", "#60788d", "#60788d", "#60788d"])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.13), title="Final classifier: test metrics", xlabel="Score (0 to 1)")
    ax.set_xticks([0, .25, .5, .75, 1])
    for bar, value in zip(bars, values):
        ax.text(value + .02, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Current results | Reused exploratory test set, n = 500", fontsize=15)
    fig.savefig(output / "final_classification.png", dpi=170)
    plt.close(fig)

    families = results["ablations"]
    names = ["Controls only", "+ Language", "+ Economic", "+ Health", "All themes"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, task, metric, title in [
        (axes[0], "regression", "rmse", "Fixed RBF-SVR | RMSE (lower is better)"),
        (axes[1], "classification", "macro_f1", "Fixed balanced logistic | macro-F1 (higher is better)"),
    ]:
        means = [f[task][metric]["mean"] for f in families]
        spreads = [f[task][metric]["fold_sd"] for f in families]
        ax.barh(names, means, xerr=spreads, capsize=4,
                color=["#60788d"] * 4 + ["#0f766e"])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, pad=14)
        ax.set_xlim(0, max(m + s for m, s in zip(means, spreads)) * 1.16)
        for i, (mean, spread) in enumerate(zip(means, spreads)):
            ax.annotate(f"{mean:.3f}", (mean + spread, i), xytext=(8, 0),
                        textcoords="offset points", va="center")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Feature-family study | Same training folds and five shared controls", fontsize=14)
    fig.savefig(output / "feature_families.png", dpi=170)
    plt.close(fig)
    print("Generated final_classification.png and feature_families.png from aggregate evidence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("report/oss_benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("report/oss_demo"))
    args = parser.parse_args()
    render(json.loads(args.results.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
