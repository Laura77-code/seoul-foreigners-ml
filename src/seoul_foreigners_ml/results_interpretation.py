"""Explain the research findings using only published aggregate evidence."""
from html import escape
import re

from .report_style import write_page


def interpretation_statistics(benchmark, audit):
    """Derive denominators and contrasts; never average group RMSE directly."""
    families = {row["family"]: row for row in benchmark["ablations"]}
    bands = {row["q11_band"]: row for row in audit["errors"]["by_true_q11_band"]}
    if any(row["suppressed"] for row in bands.values()):
        raise ValueError("Complete aggregate bands are required for this interpretation")
    n = sum(row["n"] for row in bands.values())
    sse = sum(row["n"] * row["rmse"] ** 2 for row in bands.values())
    extremes = [bands["0-6"], bands["10"]]
    boundary = [bands["7"], bands["8"]]
    boundary_n = sum(row["n"] for row in boundary)
    boundary_errors = sum(row["wrong_class_predictions"] for row in boundary)
    all_errors = sum(row["wrong_class_predictions"] for row in bands.values())
    bins = audit["errors"]["absolute_error_bins"]
    current = benchmark["tasks"]["classification"]["test"]
    previous = benchmark["tasks"]["classification"]["baseline_test"]
    integrated_rmse = families["Integrated"]["regression"]["rmse"]["mean"]
    return {
        "n": n, "pooled_rmse": (sse / n) ** .5,
        "within_one": (bins["0_to_0.5"] + bins["over_0.5_to_1"]) / n,
        "over_two": bins["over_2"] / n,
        "extreme_fraction": sum(row["n"] for row in extremes) / n,
        "extreme_sse_fraction": sum(row["n"] * row["rmse"] ** 2 for row in extremes) / sse,
        "boundary_n": boundary_n, "boundary_errors": boundary_errors,
        "boundary_error_rate": boundary_errors / boundary_n,
        "other_error_rate": (all_errors - boundary_errors) / (n - boundary_n),
        "rmse_reduction_controls": 1 - integrated_rmse / families["Controls"]["regression"]["rmse"]["mean"],
        "rmse_reduction_language": 1 - integrated_rmse / families["Language"]["regression"]["rmse"]["mean"],
        "additional_lower_detected": current["confusion_matrix"][0][0] - previous["confusion_matrix"][0][0],
        "additional_false_alerts": current["confusion_matrix"][1][0] - previous["confusion_matrix"][1][0],
        "auc_change": current["roc_auc"] - previous["roc_auc"],
    }


def interpretation_sections(benchmark, audit):
    s = interpretation_statistics(benchmark, audit)
    return [
        ("What did we learn about life satisfaction?", [
            "The results support a multidimensional predictive account of satisfaction: measured social connection, material circumstances and health-related experiences contain information beyond the shared background controls. Combining them predicts better than using any one family in the controlled comparison. This answers our opening question more precisely than naming a single winning variable: several aspects of settling in are informative together, within this survey and these models.",
            "Our software turns that question into two distinct outputs: an estimated satisfaction score and a high/lower group prediction. Neither output explains why an individual feels a certain way. The study establishes predictive associations and their limits, rather than a causal mechanism or a validated screening service.",
        ]),
        ("What do the theme comparisons demonstrate?", [
            f"With the same RBF-SVR configuration and training folds, RMSE falls from 1.106 with five controls to 1.002 with language/integration, 1.035 with economic/living inputs, 1.009 with health/difficulty inputs, and 0.950 with all 41 inputs. Integration reduces mean fold RMSE by {s['rmse_reduction_controls']:.1%} relative to controls and {s['rmse_reduction_language']:.1%} relative to the strongest individual family, language/integration. Fixed balanced logistic regression tells a compatible story: macro-F1 rises from 0.559 with controls to 0.655 with integration, versus 0.633 for language/integration.",
            "The combined inputs retain useful information beyond the language family under these algorithms. Language/integration itself includes belonging and neighborhood connections, so this result is broader than Korean fluency alone. The weaker economic-family result does not show that money is unimportant: it describes the particular questions, coding, missingness and model tested here.",
            "These comparisons keep algorithms and folds fixed, but input counts differ and the families overlap conceptually. They do not isolate each theme's unique contribution after all other themes are present. That would require remove-one-family experiments. Small gaps are descriptive; fold SD is not a significance test. The 0.655 logistic result is not the final SVC's 0.696 test macro-F1.",
        ]),
        ("What does the regression result mean?", [
            f"The final regressor's test MAE of 0.705 means an average absolute error of about seven-tenths of a Q11 point. {s['within_one']:.1%} of predictions are within one point, but {s['over_two']:.1%} miss by more than two points. RMSE is higher, at 0.993, because it penalizes large errors more strongly. R²=0.240 corresponds to about 24% less squared error than predicting this test sample's own mean; substantial variation remains unpredicted. It is not 24% accuracy or a proportion of satisfaction caused by these variables.",
            f"Average performance hides uneven errors. The 0–6 band is overestimated by 1.495 points on average, while score ten is underestimated by 1.656. Together these groups represent {s['extreme_fraction']:.1%} of the test respondents but account for {s['extreme_sse_fraction']:.1%} of total squared error. This percentage is calculated from n × RMSE² in each band, not by averaging band RMSEs. The model is much closer to the common score-eight responses, whose MAE is 0.380.",
            "This compression toward common middle/high scores limits the model's ability to distinguish very low or very high satisfaction. Limited representation of extreme scores and averaging under squared-error learning are plausible contributors, but this audit does not isolate their causes. More tuning alone is not demonstrated to solve the problem: the final test RMSE of 0.993 is practically tied with the fixed integrated SVR's 0.996.",
        ]),
        ("What does the classification result mean?", [
            "The classifier detects 118 of 172 lower responses: recall is 68.6%, so it still misses nearly one in three. Of 207 predictions labeled lower, 118 are correct and 89 are false alerts: precision is 57.0%. It correctly recognizes 239 of 328 high responses. Macro-F1=0.696 summarizes both classes with equal weight; accuracy=71.4% alone would be less informative because always predicting high already gives 65.6% accuracy and zero lower recall.",
            "There is useful discrimination, but classification is not reliable enough to identify individuals needing assistance automatically. 'Lower' is our chosen Q11<8 label, not a diagnosis or a direct measure of unmet need. Whether this error balance is acceptable depends on an intended use and its costs, which this research did not establish.",
            f"As secondary context, the current configuration detects {s['additional_lower_detected']} more lower responses than the earlier fixed SVC, while producing {s['additional_false_alerts']} more false alerts. Macro-F1 increases from 0.678 to 0.696, but accuracy falls from 73.6% to 71.4%; ROC-AUC changes only from 0.751 to 0.753 (Δ={s['auc_change']:.4f}). The main change is a more balanced operating point, with little observed change in ranking ability. This is not a dramatic improvement across all metrics. Class weighting, model selection and cutoff selection changed jointly, so their separate effects are not identified.",
            f"Boundary errors explain much of the difficulty: {s['boundary_errors']} of 143 mistakes occur at scores seven or eight. These scores are common ({s['boundary_n']}/500), but frequency is not the whole explanation: their mistake rate is {s['boundary_error_rate']:.1%}, versus {s['other_error_rate']:.1%} for the remaining scores. Turning a score into two groups places adjacent answers seven and eight on opposite sides. These descriptive results motivate a predeclared cutoff-sensitivity study, not retuning on this test set.",
        ]),
        ("What do health, language and belonging tell us?", [
            "In the current conditional permutation audit, self-rated health has the highest mean importance in both tasks. Korean proficiency is second in regression; Seoul belonging is second in classification. Shuffling health increases regression RMSE by 0.0512 and decreases classification macro-F1 by 0.0183 on average. These are performance changes in different units, not percentages of satisfaction explained or comparable effect sizes.",
            "The health result is compatible with language/integration being the strongest single family: a family-level model asks how well a collection predicts, while permutation asks how much an already fitted integrated configuration relies on one input when its information is disrupted. A strong individual input need not belong to the strongest entire family. The small classification gap between health (0.0183) and Seoul belonging (0.0151), relative to shuffle variability, does not establish an intrinsic first-versus-second ordering.",
            "The audit shuffles answers together with their missingness, and related inputs can share information. It therefore does not establish that better health causes higher satisfaction, that greater belonging necessarily changes predictions in one direction, or that these are intervention priorities. The 400 interpretation rows influenced earlier setting selection, so the rankings are conditional exploratory evidence, not independent validation.",
        ]),
        ("Why are regression and classification different in the conclusion?", [
            "Regression asks how close we get to the full 0–10 answer. Classification asks whether the answer lies below eight or at least eight. Distinguishing eight from nine helps exact-score prediction without changing the class; distinguishing seven from eight changes the class even though the scores differ by only one point. Different estimators and evaluation metrics can therefore yield different error patterns and importance rankings without contradiction.",
            "Our data make the difference concrete. For the 21 respondents who answered ten, regression MAE is 1.656 and the mean prediction is 8.344, yet the separately trained classifier correctly identifies 19/21 (90.5%) as high. For the 217 respondents who answered eight, regression MAE is only 0.380, yet classification recognizes just 145/217 (66.8%) as high. Neither task is uniformly better: one preserves score detail, while the other focuses on a chosen boundary. The classifier does not threshold the regressor's predictions.",
        ]),
        ("What can we conclude, and what remains unproven?", [
            "Research question 1: the selected social, material and health-related measurements provide complementary predictive information beyond background controls. Language/integration is the strongest individual family in the specified comparisons; health, language and belonging are prominent signals used by the current configurations. We cannot rank universal determinants of well-being from this study.",
            "Research question 2: the models capture moderate predictive structure, with important failures. Exact-score prediction is weaker at the low and upper extremes; group prediction trades missed lower responses against false alerts and is especially difficult near the label boundary. The two tasks reveal different limits of the same survey information rather than contradictory explanations of satisfaction.",
            "Nested training validation supports useful patterns (RMSE 0.952 and macro-F1 0.690), but it does not remove all study limitations. The test set was previously inspected, the survey is one cross-sectional self-reported wave, evaluation is unweighted, and subgroup fairness has not been audited. Fresh-wave validation is needed before claiming generalization or practical screening usefulness. Follow-up work should examine extreme-score performance, boundary sensitivity, correlated inputs and encoding/missingness choices within training validation.",
            "Returning to the opening question: settling in is represented by several connected circumstances, and combining their measurements helps prediction. Our contribution is evidence about which survey information the models can use, how well they can use it, and where that information remains insufficient for dependable individual prediction.",
        ]),
    ]


def render_interpretation(benchmark, audit, output, assets):
    sections = interpretation_sections(benchmark, audit)
    md = ["# What the results mean", "", "Interpretation of the current models and the controlled input-family study. All numerical statements are derived from the saved aggregate benchmark and error audit; building this report performs no fitting or selection."]
    html = '<h1>What the results mean</h1><p class="lead">Complementary survey information, moderate predictive power, and clear limits for individual prediction.</p>'
    anchors = [re.sub(r"[^\w\s-]", "", heading.lower()).replace(" ", "-") for heading, _ in sections]
    md.extend(["", "## Reading route", ""] + [f"- [{heading}](#{anchor})" for (heading, _), anchor in zip(sections, anchors)])
    html += '<ul>' + ''.join(f'<li><a href="#{anchor}">{escape(heading)}</a></li>' for (heading, _), anchor in zip(sections, anchors)) + '</ul>'
    for (heading, paragraphs), anchor in zip(sections, anchors):
        md.extend(["", "## " + heading, "", "\n\n".join(paragraphs)])
        html += f'<h2 id="{anchor}">' + escape(heading) + '</h2>'
        html += ''.join('<p>' + escape(text) + '</p>' for text in paragraphs)
        if heading == "What does the regression result mean?":
            html += '<img src="current_errors.png" alt="Correct classification rates and regression MAE by actual satisfaction band">'
        elif heading == "What does the classification result mean?":
            html += '<img src="final_classification.png" alt="Current test classification counts: 118 detected lower, 54 missed, 89 false alerts and 239 correct high">'
    md.extend(["", "## Evidence and reading route", "", "[Exact benchmark](oss_benchmark.json) · [Error and permutation audit](current_model_audit.json) · [All variables, importance tables and protocol](CURRENT_MODEL_INTERPRETATION.md) · [Full study](../docs/STUDY_GUIDE.md) · [Project overview](../README.md)", ""])
    (output / "RESULTS_INTERPRETATION.md").write_text("\n".join(md), encoding="utf-8")
    write_page(assets / "results_interpretation.html", "What the results mean", html)
