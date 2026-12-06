"""Render aggregate current-model interpretation as Markdown, HTML and figures."""
import argparse
from html import escape
import json
import os
import re
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report_style import plot_style, write_page


LABELS = {
    "Q15": "Self-rated health (Q15)", "Q20_1": "Belonging to Korea (Q20_1)",
    "Q20_2": "Belonging to Seoul (Q20_2)", "Q20_3": "Neighborhood belonging (Q20_3)",
    "Q20_4": "Belonging to origin country (Q20_4)", "SQ1": "Nationality (SQ1)",
    "SQ2": "Visa/residence status (SQ2)", "SQ7": "Sex as recorded (SQ7)",
    "SQ5": "Housing type (SQ5)", "SQ6": "Housing tenure (SQ6)",
    "SQ6_1_log1p": "Housing deposit (log)", "SQ6_2_log1p": "Monthly rent (log)",
    "korean_proficiency_10": "Korean proficiency composite", "age": "Age",
    "months_in_korea_log1p": "Residence duration (log)", "DQ3": "Income bracket (DQ3)",
    "DQ4_1": "Education level (DQ4_1)", "DQ4_2": "Education status (DQ4_2)",
    "DQ1": "Occupation (DQ1)", "DQ2": "Employment type (DQ2)",
    "Q6_1": "Language difficulty (Q6_1)",
    "Q6_2": "Childcare/education difficulty (Q6_2)",
    "Q6_3": "Adapting to Korean daily culture (Q6_3)",
    "Q6_4": "Food difficulty (Q6_4)",
    "Q6_5": "Social prejudice/discrimination difficulty (Q6_5)",
    "Q6_6": "Access to economic opportunities (Q6_6)",
    "Q6_7": "Building relationships with Koreans (Q6_7)",
    "Q6_8": "Resolving administrative complaints (Q6_8)",
    "Q6_9": "Access to skills education (Q6_9)",
    "Q6_10": "Using healthcare services (Q6_10)",
    "Q6_11": "Housing difficulty (Q6_11)",
    "Q6_12": "Visa/residence-status procedures (Q6_12)",
    "Q19_1": "Knowing neighbors (Q19_1)",
    "Q19_2": "Discussing neighborhood matters (Q19_2)",
    "Q19_3": "Mutual help among neighbors (Q19_3)",
    "Q19_4": "Local events/meetings (Q19_4)",
    "Q24_1": "Discrimination in streets/neighborhood (Q24_1)",
    "Q24_2": "Discrimination in shops/restaurants/banks (Q24_2)",
    "Q24_3": "Discrimination at public institutions (Q24_3)",
    "Q24_4": "Discrimination by landlords/agents (Q24_4)",
    "Q24_5": "Workplace discrimination (Q24_5)",
}


def feature_label(name):
    if name in LABELS:
        return LABELS[name]
    if name.startswith("Q6_"):
        return f"Living difficulty ({name})"
    if name.startswith("Q24_"):
        return f"Discrimination ({name})"
    if name.startswith("Q19_"):
        return f"Community connection ({name})"
    return name


def why_tasks_differ(result):
    reg = result["tasks"]["regression"]["permutation_importance"][0]
    clf = result["tasks"]["classification"]["permutation_importance"][0]
    same_leader = reg["feature"] == clf["feature"]
    observed = (
        f"In the current training-subset audit, {feature_label(reg['feature'])} actually ranks first "
        f"in both tasks: shuffling it increases RMSE by {reg['importance_mean']:.3f} and decreases "
        f"macro-F1 by {clf['importance_mean']:.3f}, on average. Rankings below it differ. "
        if same_leader else
        f"In the current training-subset audit, the highest mean importance is {feature_label(reg['feature'])} "
        f"for regression ({reg['importance_mean']:.3f} RMSE points) and {feature_label(clf['feature'])} "
        f"for classification ({clf['importance_mean']:.3f} macro-F1). "
    )
    return (
        "The rankings can differ because the models answer different questions. Regression predicts "
        "the full Q11 score from zero to ten, while classification predicts whether Q11 is at least "
        "eight. A feature can help predict differences within one group without helping to separate "
        "the groups at that cutoff. We also use different estimators and importance metrics: "
        "histogram gradient boosting with an increase in RMSE, and a thresholded RBF-SVC with a "
        "decrease in macro-F1. " + observed +
        "These rankings describe reliance of the refitted current configurations, not causal effects "
        "or contradictory conclusions. Their magnitudes cannot be compared directly across the two metrics."
    )


def importance_table(result, task, limit=None):
    entries = result["tasks"][task]["permutation_importance"]
    rows = ["| Feature | Mean importance | Shuffle SD |", "| --- | ---: | ---: |"]
    for row in entries[:limit]:
        rows.append(f"| {feature_label(row['feature'])} (`{row['feature']}`) | "
                    f"{row['importance_mean']:.4f} | {row['shuffle_sd']:.4f} |")
    return "\n".join(rows)


def error_tables(result):
    classification = ["| Actual Q11 | n | Actual group | Correct / wrong group | Correct-group rate |",
                      "| --- | ---: | --- | ---: | ---: |"]
    regression = ["| Actual Q11 | n | MAE | RMSE | Mean prediction error |",
                  "| --- | ---: | ---: | ---: | ---: |"]
    for row in result["errors"]["by_true_q11_band"]:
        n, band = row["n"], row["q11_band"]
        if row["suppressed"]:
            classification.append(f"| {band} | {n} | Suppressed: n < 10 | — | — |")
            regression.append(f"| {band} | {n} | — | — | — |")
        else:
            group = "Lower" if row["actual_class"] == 0 else "High"
            classification.append(f"| {band} | {n} | {group} | {row['correct_class_predictions']} / "
                                  f"{row['wrong_class_predictions']} | {row['correct_class_rate']:.1%} |")
            regression.append(f"| {band} | {n} | {row['mae']:.3f} | {row['rmse']:.3f} | "
                              f"{row['mean_prediction_error']:+.3f} |")
    return "\n".join(classification), "\n".join(regression)


def interpretation_notes(result):
    rows = {row["q11_band"]: row for row in result["errors"]["by_true_q11_band"]}
    notes = []
    if not rows["7"]["suppressed"]:
        notes.append(f"Of the 54 missed lower responses, {rows['7']['wrong_class_predictions']} "
                     "have Q11=7, immediately below the label cutoff.")
    if not rows["8"]["suppressed"]:
        notes.append(f"Of the 89 false lower alerts, {rows['8']['wrong_class_predictions']} "
                     "have Q11=8, immediately above the cutoff.")
    valid = [row for row in rows.values() if not row["suppressed"]]
    worst = max(valid, key=lambda row: row["mae"])
    notes.append(f"The largest group-level regression MAE is {worst['mae']:.3f} points for "
                 f"Q11={worst['q11_band']} (n={worst['n']}).")
    notes.append("Counts depend on group size, so compare the rates as well. Positive mean prediction "
                 "error means overestimation; negative means underestimation. These are descriptive "
                 "results on a reused test set and did not trigger any model or cutoff changes.")
    return " ".join(notes)


def error_interpretation(result):
    rows = {row["q11_band"]: row for row in result["errors"]["by_true_q11_band"]}
    if any(row["suppressed"] for row in rows.values()):
        return "Small-group suppression limits comparisons between score bands."
    n = sum(row["n"] for row in rows.values())
    boundary_n = rows["7"]["n"] + rows["8"]["n"]
    boundary_errors = rows["7"]["wrong_class_predictions"] + rows["8"]["wrong_class_predictions"]
    other_errors = sum(row["wrong_class_predictions"] for row in rows.values()) - boundary_errors
    squared_error = sum(row["n"] * row["rmse"] ** 2 for row in rows.values())
    extremes = [rows["0-6"], rows["10"]]
    return (
        f"Scores seven/eight have a {boundary_errors / boundary_n:.1%} classification mistake rate "
        f"({boundary_errors}/{boundary_n}), compared with {other_errors / (n - boundary_n):.1%} "
        f"({other_errors}/{n - boundary_n}) at other scores. The boundary difficulty remains after "
        "accounting for group size: adjacent answers fall into different classes. Regression shows "
        "a different weakness: predictions are compressed toward the common middle/high scores. "
        f"The 0–6 and ten bands account for {sum(row['n'] for row in extremes) / n:.1%} of "
        f"respondents but {sum(row['n'] * row['rmse'] ** 2 for row in extremes) / squared_error:.1%} "
        "of total squared error. The overall MAE therefore hides much poorer prediction at the "
        "extremes. These patterns describe where the models fail; they do not establish the causes "
        "of those failures or justify changing the cutoff using test results."
    )


def excerpt(result, images="report/oss_demo"):
    classification, regression = error_tables(result)
    ten = next(row for row in result["errors"]["by_true_q11_band"] if row["q11_band"] == "10")
    actual_example = ""
    if not ten["suppressed"]:
        actual_example = (
            f"An example from our actual aggregate results: among the {ten['n']} test respondents "
            f"who answered ten, the regressor's mean prediction was {10 + ten['mean_prediction_error']:.3f} "
            f"and its MAE was {ten['mae']:.3f} points. The separately trained classifier still correctly "
            f"recognized {ten['correct_class_predictions']} of them as high satisfaction "
            f"({ten['correct_class_rate']:.1%}). Predicting the exact score and identifying the group "
            "can therefore lead to different assessments of the same respondents. Our classifier "
            "does not obtain its predictions by thresholding the regression predictions."
        )
    return f"""### Current-configuration permutation importance

We froze the saved final model settings and the SVC decision cutoff. For interpretation only, we refit each estimator on **1,600 original training respondents** and shuffled each of the **41 original inputs 20 times** on the same **400 training-validation respondents**. All columns derived from an original input are transformed together by the pipeline.

**This is conditional exploratory interpretation.** The 400 rows are excluded from fitting these interpretation estimators, but they had already contributed to the earlier selection of settings and cutoff using all 2,000 training rows. These scores are not independent generalization estimates. The interpreted models are refits of the current configurations, rather than the identical fitted objects used for the final 500-person predictions. No test respondent enters permutation importance, and no variables were selected or dropped from these rankings.

For regression, positive importance is an **increase in RMSE** after shuffling. For classification, it is a **decrease in macro-F1**, with the saved cutoff held fixed. Shuffle SD describes variability between permutations, not a confidence interval or statistical significance. Correlated predictors can share information and reduce each other's measured importance.

We shuffle the original column before preprocessing, including its missing entries. The score therefore combines reliance on the answer and its missingness pattern; it does not isolate the effect of a numeric rating. For example, childcare non-applicability can carry information without proving that childcare itself causes satisfaction. The English labels below were checked against the workbook codebook.

**Regression: largest mean increases in RMSE**

{importance_table(result, 'regression', 5)}

**Classification: largest mean decreases in macro-F1**

{importance_table(result, 'classification', 5)}

![Permutation importance of the current configurations]({images}/current_importance.png)

### Why are regression and classification different in the conclusion?

> Regression predicts the full satisfaction score, while classification separates scores below eight from scores of eight or higher. A variable can help with exact scores without helping as much at that boundary. We also use different models and metrics, so their importance rankings can differ without contradicting each other. Neither ranking proves causation.

{why_tasks_differ(result)}

The health-versus-Seoul-belonging example in the original ML slide described the earlier fixed benchmark. It should not be reused as the current ranking. Here health has the highest mean importance in both tasks, while Seoul belonging ranks second in classification. The small classification gap between health and belonging, relative to shuffle variability, does not establish a definitive ordering. Rankings may differ; they do not have to have different first-place variables.

For a simple example, distinguishing scores eight and nine can help regression without changing the high class. Distinguishing seven and eight affects the class boundary. The Q11 label cutoff of eight and the classifier's decision-score cutoff are separate concepts. A high importance does not show whether higher feature values increase or decrease satisfaction; it shows the loss of predictive performance when information is disrupted.

{actual_example}

### Where the current models make mistakes

We refit the frozen final configurations on all **2,000 training respondents** and verified that their test metrics reproduce the saved experiment to an absolute tolerance of **1e-8**, including the exact **118 / 54 / 89 / 239** confusion counts. We then summarized predictions using predeclared Q11 bands. No new search was performed. Group metrics are suppressed when n < 10; no individual predictions or identifiers are published.

**Classification errors by actual score**

{classification}

For Q11 below eight, the correct-group rate is lower recall within that band. For scores eight and above, it is high recall within the band. It is not precision, which would group respondents by their predicted label.

**Regression error and direction by actual score**

{regression}

{interpretation_notes(result)}

**What the errors mean:** {error_interpretation(result)}

![Current-model errors by actual satisfaction score]({images}/current_errors.png)

The [results interpretation](report/RESULTS_INTERPRETATION.md) connects these errors to both research questions, the controlled theme comparisons and the limits of practical use.

The numerical execution record is [current_model_audit.json](report/current_model_audit.json). The [complete interpretation report](report/CURRENT_MODEL_INTERPRETATION.md) includes all 41 feature rankings and the audit protocol. The [local HTML version](report/oss_demo/current_model_audit.html) runs from aggregate evidence without respondent data.
"""


def figures(result, output):
    output.mkdir(parents=True, exist_ok=True)
    plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, task, title in zip(axes, ["regression", "classification"],
                               ["Regression: increase in RMSE", "Classification: decrease in macro-F1"]):
        entries = result["tasks"][task]["permutation_importance"][:8]
        ax.barh([fill(feature_label(row["feature"]), 32) for row in entries],
                [row["importance_mean"] for row in entries],
                xerr=[row["shuffle_sd"] for row in entries], capsize=3,
                color="#0f766e" if task == "regression" else "#c45113")
        ax.invert_yaxis()
        ax.axvline(0, color="#60788d", linewidth=.8)
        ax.set_title(title, fontsize=12, pad=14)
        ax.set_xlabel("Mean score deterioration after shuffling")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Current configurations refit for interpretation | 400 training-validation rows, 20 shuffles",
                 fontsize=13)
    fig.savefig(output / "current_importance.png", dpi=170)
    plt.close(fig)
    valid = [row for row in result["errors"]["by_true_q11_band"] if not row["suppressed"]]
    labels = [f"Q11 {row['q11_band']} (n={row['n']})" for row in valid]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    axes[0].barh(labels, [row["correct_class_rate"] for row in valid], color="#0f766e")
    axes[0].set(xlim=(0, 1.13), title="Classification: correct-group rate", xlabel="Proportion correctly classified")
    axes[1].barh(labels, [row["mae"] for row in valid], color="#60788d")
    axes[1].set(title="Regression: mean absolute error", xlabel="Q11 points (lower is better)")
    axes[1].margins(x=.25)
    for ax, key, percent in [(axes[0], "correct_class_rate", True), (axes[1], "mae", False)]:
        for index, row in enumerate(valid):
            label = f"{row[key]:.1%}" if percent else f"{row[key]:.3f}"
            ax.annotate(label, (row[key], index), xytext=(6, 0), textcoords="offset points", va="center")
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Frozen current models | Descriptive errors on the reused test sample, n = 500", fontsize=13)
    fig.savefig(output / "current_errors.png", dpi=170)
    plt.close(fig)


def render(result_path, output, readme=None, assets_dir=None):
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assets = assets_dir if assets_dir is not None else output / "oss_demo"
    figures(result, assets)
    summary = excerpt(result)
    full = summary.replace("report/oss_demo/", "oss_demo/").replace("](report/", "](")
    full += "\n## All original-input importances\n\n### Regression: increase in RMSE\n\n"
    full += importance_table(result, "regression")
    full += "\n\n### Classification: decrease in macro-F1\n\n" + importance_table(result, "classification")
    full += "\n\n## Execution protocol\n\n```json\n" + json.dumps(result["protocol"], indent=2) + "\n```\n"
    (output / "CURRENT_MODEL_INTERPRETATION.md").write_text(
        "# Current model variables and errors\n\n" + full, encoding="utf-8")
    rows = []
    for row in result["errors"]["by_true_q11_band"]:
        if not row["suppressed"]:
            rows.append(f"<tr><td>{escape(row['q11_band'])}</td><td>{row['n']}</td>"
                        f"<td>{row['correct_class_rate']:.1%}</td><td>{row['wrong_class_predictions']}</td>"
                        f"<td>{row['mae']:.3f}</td><td>{row['mean_prediction_error']:+.3f}</td></tr>")
    body = "<h1>What the models use, and where they fail</h1>"
    body += "<p class=\"lead\">An interpretation of the current model configurations, with frozen settings and an error audit of the reused test sample.</p>"
    body += "<h2>Which information do the models rely on?</h2><p>For interpretation, estimators were refit on 1,600 training respondents and evaluated on 400 other training respondents. Each original input was shuffled 20 times. No test rows entered permutation importance.</p>"
    body += "<p class=\"context\">The 400 rows contributed to earlier setting/cutoff selection. This is conditional exploratory interpretation, not independent validation. Error bars show shuffle SD, not confidence intervals. Magnitudes use different units in the two tasks.</p>"
    body += '<img src="current_importance.png" alt="RMSE increases for regression and macro-F1 decreases for classification, with shuffle variation">'
    body += "<h2>Why are regression and classification different in the conclusion?</h2><blockquote>" + escape(why_tasks_differ(result)) + "</blockquote>"
    body += "<p>Regression retains score differences within each group. Classification focuses on a boundary at Q11=8. A feature can help distinguish eight from nine without helping to separate seven from eight. The classifier is trained separately; it does not threshold the regressor's predictions.</p>"
    body += "<h2>Which scores are difficult to predict?</h2><p>" + escape(interpretation_notes(result)) + "</p>"
    body += '<p>' + escape(error_interpretation(result)) + '</p>'
    body += '<div class="table-wrap"><table><thead><tr><th>Actual Q11</th><th>n</th><th>Correct group</th><th>Wrong group</th><th>MAE (points)</th><th>Mean error (points)</th></tr></thead><tbody>'
    body += "".join(rows) + '</tbody></table></div><img src="current_errors.png" alt="Classification recognition and regression absolute error by actual satisfaction score band">'
    body += "<p class=\"context\">For lower bands, correct-group rate is lower recall; for high bands, high recall. Positive mean error indicates overestimation. Groups under ten are suppressed. All results are aggregate.</p>"
    body += "<h2>What these rankings do not establish</h2><p>Permutation importance includes the information in the answer and its missingness pattern. Correlated inputs can share information. Rankings measure fitted-model reliance, not causal effects, direction of influence or policy priority.</p>"
    body += '<p>Health leading the individual-input audit is compatible with language/integration being the strongest entire family: they are different comparisons. A single input can be useful even when its whole family is weaker. Read <a href="results_interpretation.html">what the results mean</a> for the research-question answers and the limits of individual prediction.</p>'
    write_page(assets / "current_model_audit.html", "Current variables and model errors", body)
    if readme is not None:
        text = readme.read_text(encoding="utf-8")
        start, end = "<!-- CURRENT-MODEL-AUDIT:START -->", "<!-- CURRENT-MODEL-AUDIT:END -->"
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError("README must contain exactly one current-audit marker pair")
        def relative_link(match):
            target = match.group(1)
            if target.startswith(("http:", "https:", "#")):
                return match.group(0)
            return "](" + Path(os.path.relpath(Path.cwd() / target, readme.resolve().parent)).as_posix() + ")"
        summary = re.sub(r"\]\(([^)]+)\)", relative_link, summary)
        before, tail = text.split(start)
        _, after = tail.split(end)
        readme.write_text(before + start + "\n\n" + summary + "\n" + end + after, encoding="utf-8")
    print("Rendered current-model figures, Markdown and local HTML from aggregate evidence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("report/current_model_audit.json"))
    parser.add_argument("--output", type=Path, default=Path("report"))
    parser.add_argument("--update-guide", "--update-readme", dest="update_readme", type=Path, help="Update the tagged audit section in a study guide")
    args = parser.parse_args()
    render(args.results, args.output, args.update_readme)


if __name__ == "__main__":
    main()
