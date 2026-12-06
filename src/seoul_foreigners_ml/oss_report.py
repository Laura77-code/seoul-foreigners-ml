"""Build the public demonstration from saved aggregate evidence, without survey data."""
import argparse
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report_style import plot_style, write_page

def render(result_path, output):
    result = json.loads(result_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for ax, task, metric, title in [
        (axes[0], "regression", "rmse", "Nested CV RMSE · lower is better"),
        (axes[1], "classification", "macro_f1", "Nested CV macro-F1 · higher is better"),
        (axes[2], "classification", "lower_recall", "Nested CV lower-group recall"),
    ]:
        data = result["tasks"][task]
        means = [data[key][metric]["mean"] for key in ("baseline_cv", "nested_cv")]
        sd = [data[key][metric]["fold_sd"] for key in ("baseline_cv", "nested_cv")]
        bars = ax.bar(["Fixed benchmark", "Selected procedure"], means,
                      color=["#60788D", "#0F766E"], yerr=sd, capsize=5)
        ax.set_title(title, fontsize=12, pad=16)
        ax.set_ylim(0, max(means) * 1.3 + .04)
        for bar, value, spread in zip(bars, means, sd):
            ax.annotate(f"{value:.3f}", (bar.get_x()+bar.get_width()/2, value + spread),
                        xytext=(0, 10), textcoords="offset points", ha="center", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    protocol = result["protocol"]
    fig.suptitle(
        f"Training-only selection study · {protocol['outer_folds']} outer folds / "
        f"{protocol['inner_folds']} inner folds", fontsize=16
    )
    fig.savefig(output / "validation.png", dpi=170)
    plt.close(fig)

    clf = result["tasks"]["classification"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, key, title in zip(axes, ("baseline_test", "test"), ("Fixed SVC", "Selected classifier")):
        cm = np.array(clf[key]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=500)
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["Lower", "High"],
               yticklabels=["Lower", "High"], xlabel="Predicted", ylabel="Actual", title=title)
        for (r,c), value in np.ndenumerate(cm):
            ax.text(c,r,str(value),ha="center",va="center",fontsize=17,color="#17283D")
    fig.suptitle("Exploratory reused test set · 500 respondents", fontsize=14)
    fig.savefig(output / "confusion.png", dpi=170)
    plt.close(fig)

    metrics = [
        ("Regression RMSE", "regression", "rmse", "lower"),
        ("Regression MAE", "regression", "mae", "lower"),
        ("Regression R²", "regression", "r2", "higher"),
        ("Classification macro-F1", "classification", "macro_f1", "higher"),
        ("Lower-group recall", "classification", "lower_recall", "higher"),
        ("Lower-group precision", "classification", "lower_precision", "higher"),
        ("Classification accuracy", "classification", "accuracy", "higher"),
        ("Classification ROC-AUC", "classification", "roc_auc", "higher"),
    ]
    rows = []
    for label,task,key,direction in metrics:
        t=result["tasks"][task]
        rows.append(f"<tr><th>{label} ({direction} is better)</th>"
                    f"<td>{t['baseline_test'][key]:.3f}</td><td>{t['test'][key]:.3f}</td></tr>")
    ablation = []
    for family in result["ablations"]:
        ablation.append(f"<tr><th>{escape(family['family'])}</th><td>{family['features']}</td>"
                        f"<td>{family['regression']['rmse']['mean']:.3f}</td>"
                        f"<td>{family['classification']['macro_f1']['mean']:.3f}</td></tr>")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Seoul Survey · Validation report</title>
<style>
body{font:17px/1.6 system-ui,sans-serif;color:#203247;background:#f4f7f9;margin:0}
main{max-width:1100px;margin:auto;padding:40px 24px}h1{font-size:36px;line-height:1.2}
h2{margin-top:40px}img{width:100%;height:auto;background:white;border-radius:8px}
table{border-collapse:collapse;width:100%;background:white}
th,td{padding:12px;text-align:left;border-bottom:1px solid #d9e2e8}
td{text-align:right}pre{white-space:pre-wrap;background:#e6eef1;padding:20px}
p{max-width:85ch}.note{border-left:4px solid #0f766e;padding-left:16px}
</style><main><h1>Life satisfaction among foreign residents in Seoul</h1>
<p>Compare a fixed benchmark with a model-selection procedure tested using nested cross-validation.
This report runs entirely from saved aggregate results.</p>
<h2>Does model selection improve validation performance?</h2>
<img src="validation.png" alt="Fixed versus selected model procedures on nested validation RMSE, macro-F1 and lower recall">
<p>Error bars show fold standard deviations. They describe variation across folds and provide no significance test.</p>
<h2>What happens to the actual test errors?</h2>
<p class="note">These 500 test respondents were inspected in earlier development.
Scores are an exploratory comparison. No fresh independent sample has been evaluated.</p>
<table><tr><th>Metric</th><th>Fixed benchmark</th><th>Selected procedure</th></tr>""" + "".join(rows) + """</table>
<img src="confusion.png" alt="Confusion matrices for the fixed and selected classifiers">
<h2>What does each feature family add beyond background controls?</h2>
<p>These comparisons use fixed RBF-SVR for regression and fixed balanced logistic regression for classification.
Each family includes the same five controls and uses the same training folds.
The estimates answer a different question from selecting a separate algorithm for every family.</p>
<table><tr><th>Input family</th><th>Input count</th><th>CV RMSE</th><th>CV macro-F1</th></tr>""" + "".join(ablation) + """</table>
<h2>How was the procedure evaluated?</h2>
<p>For each outer fold, inner validation selects model settings. Classification also chooses a score
threshold using only that outer fold's fitting sample. The untouched outer validation rows evaluate
the complete procedure. The final choices are refit on the 2,000 training respondents.</p>
<h2>Selected configurations</h2><pre>""" + escape(json.dumps({
        task: result["tasks"][task]["final_choice"] for task in result["tasks"]
    }, indent=2)) + """</pre>
<p>Interpretation · These are associations in self-reported survey responses.
A score below eight is a project label. Individual assistance decisions require stronger evidence.
See the repository README for data access, references, contribution history and code license.</p></main></html>"""
    body = page[page.index("<h1>"):page.index("</main>")]
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")
    write_page(output / "comparison.html", "Benchmark context and validation", body)
    print("Generated comparison.html and benchmark-context figures.")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("report/oss_benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("report/oss_demo"))
    args = parser.parse_args()
    if not args.results.exists():
        parser.error(f"Aggregate results are missing: {args.results}. Run the benchmark first.")
    render(args.results, args.output)


if __name__ == "__main__":
    main()
