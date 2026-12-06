"""Build the complete offline project demonstration from canonical aggregate JSON."""
import argparse
import base64
from html import escape
import json
from pathlib import Path
import shutil

from .audit_report import render as render_audit, interpretation_notes, feature_label
from .oss_report import render as render_comparison
from .overview_figures import render as render_overview
from .report_style import ASSETS, write_page, refresh_navigation
from .results_interpretation import render_interpretation, interpretation_statistics


def input_diagram(path):
    """An explanatory feature-to-target diagram; no inferred or synthetic results."""
    font = base64.b64encode((ASSETS / "fonts/jakarta.ttf").read_bytes()).decode()
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="340" viewBox="0 0 1200 340" role="img" aria-labelledby="title desc">
<title id="title">Survey inputs and prediction tasks</title><desc id="desc">Nine language, nine economic and eighteen health or difficulty inputs plus five shared controls form forty-one inputs. Regression predicts Q11 from zero to ten; classification predicts whether Q11 is at least eight.</desc>
<style>@font-face{{font-family:J;src:url(data:font/ttf;base64,{font})}}text{{font-family:J,sans-serif;fill:#0f172a}}.small{{font-size:18px;fill:#475569}}.label{{font-size:23px;font-weight:650}}</style>
<rect width="1200" height="340" fill="#f8fafc"/>
<text x="36" y="46" font-size="25" font-weight="700">Survey inputs and prediction tasks</text>
<text x="36" y="112" class="label">Language and integration</text><text x="36" y="146" class="small">9 inputs · skills, connection and belonging</text>
<text x="36" y="200" class="label">Economic and living conditions</text><text x="36" y="234" class="small">9 inputs · work, income, education and housing</text>
<text x="36" y="288" class="label">Health, difficulties and discrimination</text><text x="36" y="322" class="small">18 inputs + 5 shared controls across all themes</text>
<path d="M535 95 V282 M535 186 H715 M715 112 V258 M715 112 H755 M715 258 H755" fill="none" stroke="#94a3b8" stroke-width="2"/>
<text x="555" y="171" font-size="22" font-weight="700">41 inputs</text>
<text x="780" y="105" font-size="25" font-weight="700" style="fill:#0f766e">Regression</text><text x="780" y="140" class="small">Predict the full Q11 score (0–10)</text>
<text x="780" y="243" font-size="25" font-weight="700" style="fill:#c2410c">Classification</text><text x="780" y="278" class="small">Predict Q11 ≥ 8 versus Q11 &lt; 8</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def build(benchmark_path, audit_path, output):
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    render_comparison(benchmark_path, output)
    render_overview(benchmark, output)
    render_audit(audit_path, output.parent, assets_dir=output)
    render_interpretation(benchmark, audit, output.parent, output)
    interpretation = interpretation_statistics(benchmark, audit)
    shutil.copyfile(ASSETS / "workflow.svg", output / "workflow.svg")
    input_diagram(output / "overview.svg")
    reg = benchmark["tasks"]["regression"]
    clf = benchmark["tasks"]["classification"]
    lower_ok, lower_missed = clf["test"]["confusion_matrix"][0]
    false_lower, high_ok = clf["test"]["confusion_matrix"][1]
    ten = next(row for row in audit["errors"]["by_true_q11_band"] if row["q11_band"] == "10")
    rows = []
    for label, task, metric in [("Regression RMSE · Q11 points ↓", reg, "rmse"),
                                ("Regression MAE · Q11 points ↓", reg, "mae"),
                                ("Regression R² ↑", reg, "r2"),
                                ("Classification macro-F1 ↑", clf, "macro_f1"),
                                ("Lower-satisfaction recall ↑", clf, "lower_recall"),
                                ("Lower-satisfaction precision ↑", clf, "lower_precision")]:
        cv, test = task["nested_cv"][metric], task["test"][metric]
        rows.append(f'<tr><th scope="row">{escape(label)}</th><td class="num">{cv["mean"]:.3f} ± {cv["fold_sd"]:.3f}</td><td class="num">{test:.3f}</td></tr>')
    body = '''<h1>Life satisfaction among foreign residents in Seoul</h1>
<p class="lead">What can language, material conditions and health tell us about reported satisfaction when living abroad?</p>
<p>We built a questionnaire-aware Python research toolkit around the 2025 Seoul Survey: 2,500 respondents, 41 inputs, shared preprocessing, controlled experiments, nested model selection and an audit of the mistakes.</p>
<p><a href="#results">Read the results</a> · <a href="#method">Follow the process</a> · <a href="current_model_audit.html">Explore variables and errors</a></p>
<img src="overview.svg" alt="Three thematic input families plus shared controls support score regression and binary classification">
<h2 id="results">Useful patterns, with substantial individual uncertainty</h2>
<div class="table-wrap"><table><thead><tr><th>Metric</th><th>Outer CV: mean ± fold SD</th><th>Reused test, n=500</th></tr></thead><tbody>'''
    body += "".join(rows) + '</tbody></table></div>'
    body += f'''<p class="context">CV estimates the complete selection procedure; the test evaluates the final training-selected configurations. Fold SD is descriptive variability. These are different evaluation settings, not repeated measurements of one fitted object.</p>
<div class="notice"><p><strong>Previously inspected holdout.</strong> Test respondents were excluded from fitting and this extension's search, but their results were consulted in earlier project work. New respondents are needed for independent confirmation.</p></div>
<h2>What these results tell us</h2>
<p><strong>Several circumstances add predictive information together.</strong> In the controlled input-family study, integration reduces mean fold RMSE by {interpretation['rmse_reduction_controls']:.1%} relative to background controls and {interpretation['rmse_reduction_language']:.1%} relative to language/integration, the strongest individual family. These are fixed-SVR comparisons, not causal contributions or gains from the final tuning.</p>
<p><strong>Individual predictions remain uncertain.</strong> {interpretation['within_one']:.1%} of regression predictions are within one Q11 point. The 0–6 and ten groups comprise {interpretation['extreme_fraction']:.1%} of respondents but contribute {interpretation['extreme_sse_fraction']:.1%} of squared error: the average score hides poorer performance at the extremes. Classification detects around two thirds of lower responses, with false alerts making up 43% of its lower predictions.</p>
<p><strong>The tasks expose different limitations.</strong> Regression loses precision at the extremes; classification struggles around seven versus eight. Read <a href="results_interpretation.html">what the results mean</a> for the research-question answers, domain-versus-feature interpretation and practical implications.</p>
<h2>The classification mistakes matter</h2>
<img src="final_classification.png" alt="The final classifier detects {lower_ok} lower cases, misses {lower_missed} and produces {false_lower} false lower alerts">
<p>The classifier recognizes {lower_ok} of {lower_ok + lower_missed} lower-satisfaction responses, while {false_lower} of its {lower_ok + false_lower} lower predictions are false alerts. Macro-F1 balances both groups; accuracy alone would hide how a majority-only model misses every lower response.</p>
<h2>Scores near the boundary are difficult</h2>
<img src="current_errors.png" alt="Recognition rates and regression MAE for actual score bands 0–6, 7, 8, 9 and 10">'''
    body += '<p>' + escape(interpretation_notes(audit)) + '</p>'
    body += f'<p>The mistake rate at seven/eight is {interpretation["boundary_error_rate"]:.1%}, versus {interpretation["other_error_rate"]:.1%} at other scores. Errors concentrate near the chosen boundary even after accounting for how common those scores are. This does not validate eight as a clinical or assistance threshold.</p>'
    body += f'''<h2 id="method">A shared preparation and evaluation process</h2>
<img src="workflow.svg" alt="Audited survey data split into training selection and a reserved, previously inspected test sample">
<p>Special code 9 becomes missing only where the codebook defines non-applicability. Nominal inputs use a missing category and one-hot encoding; ordinal/numeric inputs use fitting-fold medians, missingness indicators and scaling. Age, combined residence duration, language skills and logged housing amounts are constructed explicitly.</p>
<p>Five outer folds evaluate selection within three inner folds. Classification settings and its prediction cutoff are chosen using training CV macro-F1. The final histogram gradient boosting regressor and balanced RBF-SVC are fitted on all 2,000 training rows.</p>
<h2>What each theme contributes</h2><img src="feature_families.png" alt="Each feature family improves prediction over shared controls under fixed comparison algorithms">
<p>Language/integration is the strongest individual input family in this matched-fold study. The integrated input set performs best under the specified fixed algorithms. This measures predictive information, not unique causal contributions.</p>
<h2>Different tasks can yield different interpretations</h2>
<p>Regression predicts the full score; classification separates scores below eight from scores of eight or higher. For the {ten["n"]} respondents who answered ten, the regressor averages {10 + ten["mean_prediction_error"]:.3f}, yet the separate classifier recognizes {ten["correct_class_predictions"]} as high. Group recognition can succeed while exact-score prediction remains imperfect.</p>
<p>In the current conditional permutation audit, self-rated health has the highest mean importance in both tasks. Korean proficiency is second in regression and Seoul belonging second in classification. Read the <a href="current_model_audit.html">current audit</a> for units, shuffle variability and limitations.</p>
<h2>Reproduce this demonstration</h2><pre><code>python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install --no-deps .
seoul-survey-build
python -m pytest -q</code></pre>
<p>The demonstration reads saved aggregate evidence and uses no network or private survey data. Model fitting requires the separately obtained workbook. The source README links the full study, exact variables, development history, attribution and license.</p>'''
    write_page(output / "index.html", "Seoul Survey: complete project demonstration", body)
    refresh_navigation(output)
    print("Built the complete offline project demonstration: index.html, current audit, comparison and figures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("report/oss_benchmark.json"))
    parser.add_argument("--audit", type=Path, default=Path("report/current_model_audit.json"))
    parser.add_argument("--output", type=Path, default=Path("report/oss_demo"))
    args = parser.parse_args()
    build(args.benchmark, args.audit, args.output)


if __name__ == "__main__":
    main()
