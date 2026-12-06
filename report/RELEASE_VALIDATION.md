# Release validation: current ML and OSS submission

Prepared for the December 6, 2026 OSS deadline. Documentation/reporting release: **0.4.0**. The canonical numerical benchmark and current-model audit are unchanged from the validated 0.3.0 execution.

## 1. Clean, pinned environment

A new Windows virtual environment was created using **Python 3.12.6**, without system site packages or the user's package directory. The numerical stack is NumPy 1.26.4, pandas 2.2.3, SciPy 1.17.1 and scikit-learn 1.8.0. The full runtime/test snapshot contains 34 pinned dependencies in [requirements-lock.txt](../requirements-lock.txt). The package declares its runtime dependencies and requires Python 3.12; its build backend is also pinned.

The clean install passed `python -m pip check`. Notebook UI dependencies are separated into [requirements-notebooks.txt](../requirements-notebooks.txt), so report generation and public tests do not require installing the entire Jupyter application suite.

## 2. Numerical reproduction of the frozen final configurations

The current audit reconstructs the saved final estimator settings and the exact classifier decision cutoff of **−0.04167558109060865**. It performs no algorithm, parameter, feature or threshold search. Both estimators are fitted on the original 2,000 training respondents and evaluated on the original 500 test respondents.

Every reproduced regression and classification scalar metric has **zero absolute difference** from the saved execution in this clean local run. The classification confusion matrix is exactly:

| Actual / predicted | Lower | High |
| --- | ---: | ---: |
| Lower | 118 | 54 |
| High | 89 | 239 |

The program accepts a maximum scalar difference of 1e-8 to account for numerical platform variation, and requires exact confusion counts. It fails if these checks do not hold. This check reproduces the final configurations; it does **not** claim that the whole nested grid search was re-executed for this release audit.

## 3. Current variables and interpretation

The audit refits each saved configuration on 1,600 original training respondents and measures original-input permutation importance on the same other 400 training respondents, with 20 shuffles per feature. The settings/cutoff were previously selected using all 2,000 training rows. Consequently, this is **conditional exploratory interpretation**, not independent validation of model selection.

Health (Q15) has the largest mean importance in both current-configuration refits: **0.0512 increase in RMSE** and **0.0183 decrease in macro-F1**. Seoul belonging ranks second in classification, at **0.0151**. The small classifier ordering gap and shuffle variability do not establish a definitive ranking. The earlier ML slide's different leaders belong to the old benchmark and are not reused as current results.

The [interpretation report](CURRENT_MODEL_INTERPRETATION.md) answers “Why are regression and classification different in the conclusion?” directly, with an example based on the test-score-ten group. It explains why regression and classification can have different rankings and different assessments of the same respondents. Neither importance metric estimates causation or direction of influence.

## 4. Current error audit

Predeclared actual-score bands are 0–6, 7, 8, 9 and 10. Groups smaller than ten have detailed metrics suppressed. Only aggregate results are exported.

- 39 of the 54 missed lower responses have Q11=7.
- 72 of the 89 false lower alerts have Q11=8.
- Regression mean error is +1.495 points in the 0–6 band and −1.656 at score ten.
- Score ten has regression MAE 1.656, while the separate classifier correctly labels 19/21 of those respondents as high. Exact-score accuracy and group recognition are different tasks.

The test set had been inspected before this release. Its error analysis is descriptive and did not cause any changes in model settings or the cutoff. No respondent IDs, row-level predictions or raw workbooks are included in the public artifacts.

## 5. Software checks and reports

The local suite completed with **21 passed, 1 skipped**. The skipped test needs the private raw workbook, which is deliberately absent from the public checkout. Checks include fixed-cutoff behavior, target exclusion, metric orientation, aggregate error totals, small-group suppression, documentation/assets and consistency between the current audit and the original saved evidence. The interpretation check verifies pooled squared error, boundary denominators and the recall/false-alert contrast against the canonical records.

All six notebook files passed notebook-format and Python-code syntax checks. This is not a claim that CI re-executed the private-data notebooks.

Public reproduction commands are:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
python scripts/verify_release.py
seoul-survey-build --output build/demo
python scripts/check_documentation.py
```

The CI workflow runs these public checks on Windows and Linux with Python 3.12. See [GitHub Actions](https://github.com/Laura77-code/seoul-foreigners-ml/actions/workflows/ci.yml) for the actual status of the submitted commit. The generated figures were also visually inspected for labels, metric units and layout.

The report interface was checked at 1440px desktop and 390px mobile widths. All four report pages, including the results interpretation, loaded their local fonts and figures without browser errors or page-level horizontal overflow. Figures can be opened at full resolution and panned on narrow screens. The workflow diagram passed Archify schema, source-reference, artifact and browser gates. These presentation checks do not add new predictive evidence.

## 6. Submission identity

The final submission consists of the public repository's `main` version and a source ZIP generated from the same Git commit. Git history preserves the real team contributions. The archive includes code, requirements, tests, aggregate results, reports, references and the MIT license; it excludes environments, private survey data and individual predictions. The ZIP's Git archive metadata identifies its source commit.

The README explains the complete study. The [results interpretation](RESULTS_INTERPRETATION.md) now connects both research questions to the controlled theme comparisons, current errors, feature reliance and limits of practical use. Derived proportions use the saved aggregate counts; squared-error shares use n × RMSE² rather than averages of band RMSEs. The source data retain the provider's terms and must be obtained separately for model fitting. Fresh-wave validation, causal conclusions and a subgroup fairness audit remain outside the completed scope.
