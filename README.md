# Life satisfaction among foreign residents in Seoul

[![CI](https://github.com/Laura77-code/seoul-foreigners-ml/actions/workflows/ci.yml/badge.svg?branch=oss%2Fvalidated-benchmark)](https://github.com/Laura77-code/seoul-foreigners-ml/actions/workflows/ci.yml)
[![MIT code license](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)

An open-source Python toolkit for comparing life-satisfaction models, auditing survey features and investigating errors in the smaller satisfaction group.

**The improvement study detects more lower-satisfaction responses.** Mean validation recall increased from **43.8% to 67.2%**, and macro-F1 increased from **0.659 to 0.690**. This costs some precision and overall accuracy. Regression performance is effectively tied with the original benchmark.

![Executed validation comparison](report/oss_demo/validation.png)

The figure compares the fixed integrated model with the complete selection procedure on the same five outer training folds. Error bars show descriptive fold standard deviations.

## Run the public demo

The aggregate report is included. Download or clone the repository and open report/oss_demo/index.html in a browser. GitHub's file viewer shows its HTML source. To regenerate the demo, run:

    git clone --branch oss/validated-benchmark https://github.com/Laura77-code/seoul-foreigners-ml.git
    cd seoul-foreigners-ml
    python -m venv .venv
    # Windows PowerShell
    .venv\Scripts\Activate.ps1
    $env:PYTHONUTF8 = "1"
    # macOS / Linux: source .venv/bin/activate
    python -m pip install -r requirements.txt -r requirements-dev.txt
    python -m pip install .
    seoul-survey-report
    python -m pytest -q
    python scripts/verify_release.py

If PowerShell restricts activation, call .venv\Scripts\python.exe directly. The report can also run with python -m seoul_foreigners_ml.oss_report.

The demo requires **no respondent data**. It reads the saved aggregate JSON and produces HTML and two PNG figures. Keep the HTML and its images together. [Open the local report](report/oss_demo/index.html).

## Our research questions

As foreign residents studying in Korea, we wanted to understand which measured circumstances go with satisfaction in Seoul and how well models can predict it.

1. What predictive information does each theme add beyond shared background controls?
2. Can training-only model selection improve recognition of lower-satisfaction responses?
3. What do the errors imply about the limits of individual prediction?

This is one observational survey wave. A separate identification design would be required to estimate causal effects.

## Dataset and targets

The 2025 Seoul Survey foreign-resident sample has **2,500 unique respondents and 157 original columns**. Many numeric values are category codes. Q11 is a self-reported overall life-satisfaction score from zero to ten.

- **Regression** predicts the Q11 score.
- **Classification** predicts high satisfaction, Q11 of at least eight. The lower group includes respondents who answered seven. This cutoff is an operational project choice.

There are 1,638 high and 862 lower responses overall. The fixed 500-person test set contains 328 high and 172 lower cases. Always predicting high gets 65.6% test accuracy and zero lower recall.

### The 41 inputs

| Family | Theme-specific inputs | Examples |
| --- | ---: | --- |
| Language and integration | 9 | Q19 community connection, Q20 belonging, composite Korean proficiency |
| Economic and living | 9 | Work, income brackets, education, housing type/tenure, log deposit and rent |
| Health and discrimination | 18 | Q15 health, 12 Q6 difficulty items, 5 Q24 discrimination items |
| Shared controls | 5, counted once | Nationality, visa/residence status, sex as recorded, age, logged stay |

Total: 9 + 9 + 18 + 5 = **41 original modeling inputs**. One-hot encoding and missingness indicators increase the processed matrix width. See [the exact feature lists](src/seoul_foreigners_ml/feature_sets.py).

The themes organize different parts of settling in: communication and social connection; material and housing conditions; and health, daily difficulties and discrimination. We chose the survey items by their codebook meaning, before the OSS comparison, rather than selecting the questions with the best test scores. Shared controls make the comparisons use the same background information. These themes are research groupings, not clusters learned from the data, and the survey alone cannot establish that they are the only relevant domains.

We exclude identifiers, Q11 and its derived label, survey weights as predictors and Q4/Q10/Q14 satisfaction-adjacent items. Feature scope follows the codebook and research themes.

### Codebook-aware preprocessing

- Selected Q6 and Q24 values of 9 mean non-applicability and become missing.
- Nominal inputs use a separate missing category (-1), then one-hot encoding.
- Ordinal and numeric inputs use the fitting sample's median, missingness indicators and StandardScaler.
- Age is 2025 minus birth year. Stay combines years and months. Four language skills are averaged and rescaled from 1–5 to 0–10.
- Stay, deposit and rent use ln(1+x), compressing large values while preserving valid zeros and order. Housing amounts were recorded in units of 10,000 KRW.
- All learned preprocessing runs **inside each fitting fold**. The evaluation rows only use the fitted transformations.

Income is an ordered bracket, one-hot encoded to avoid treating its code as an equally spaced monetary value. Alternative ordinal representations remain a sensitivity question.

## Results and their interpretation

### Nested validation within the 2,000 training respondents

| Metric | Fixed integrated benchmark | Selected procedure |
| --- | ---: | ---: |
| Regression RMSE, lower is better | **0.950** | 0.952 |
| Classification macro-F1 | 0.659 | **0.690** |
| Lower recall | 43.8% | **67.2%** |
| Lower precision | **63.2%** | 56.8% |
| High recall | **86.6%** | 72.8% |
| Classification accuracy | **71.8%** | 70.9% |

These are mean outer-fold metrics. The selected procedure includes inner parameter selection and classifier threshold tuning. Macro-F1 improves, while regression has no demonstrated validation improvement.

The main gain is a better balance between the two groups. On the reused test, ROC-AUC changes very little, so the evidence supports a better operating point rather than a major improvement in ranking ability. This matters for our objective: fewer lower-satisfaction responses are overlooked, while more high-satisfaction respondents receive an incorrect lower prediction.

### Exploratory comparison on the same 500 test respondents

| Metric | Fixed integrated benchmark | Selected procedure |
| --- | ---: | ---: |
| Regression RMSE | 0.996 | 0.993 |
| Regression R² | 0.235 | 0.240 |
| Classification macro-F1 | 0.678 | **0.696** |
| Lower recall | 45.3% | **68.6%** |
| Lower precision | **67.2%** | 57.0% |
| High recall | **88.4%** | 72.9% |
| Classification accuracy | **73.6%** | 71.4% |
| Classification ROC-AUC | 0.751 | 0.753 |

![Executed test error comparison](report/oss_demo/confusion.png)

The selected classifier detects **118 lower cases and misses 54**, compared with 78 detected and 94 missed before. It also incorrectly marks **89 high cases as lower**, compared with 38 before. This improves coverage of the smaller group at a cost in false alerts.

The final training-selected classifier is RBF-SVC with C=1, gamma=scale and balanced class weights. Its score threshold is about -0.042. The regression search selected histogram gradient boosting, though nested validation RMSE was slightly higher than fixed SVR. Exact settings and fold choices are in [the aggregate execution record](report/oss_benchmark.json).

**The test set was inspected in earlier development.** These rows stayed outside fitting and this run's selection, but their scores are an exploratory comparison on a reused holdout. New respondents are required for independent confirmation. Numerical differences here establish no statistical-significance claim.

## Validation design

    2,500 respondents
      2,000 training respondents
        5 outer folds
          outer fitting sample
            3 inner folds select algorithm and settings
            training-only CV selects the classifier score threshold
          outer validation rows evaluate the complete procedure
      500 previously inspected test respondents
        evaluate the final training-selected pipeline

The original fixed models use the same outer validation respondents. Preprocessing stays inside pipelines. Seeds and saved IDs keep the comparisons matched.

The outer scores are internal validation of this specified selection procedure. The broader project design was developed using these training respondents, so a genuinely new sample remains necessary for independent validation.

- Regression search compares RBF-SVR, Ridge and histogram gradient boosting.
- Classification search compares RBF-SVC and logistic regression with regularization settings and balanced/unweighted penalties.
- Threshold tuning compares 51 score cutoffs using training CV macro-F1.

The full procedure is in [oss_benchmark.py](src/seoul_foreigners_ml/oss_benchmark.py). Any broader search should retain the separation between fitting, selection and outer evaluation.

### Why these models?

| Model | Plain-English explanation and role |
| --- | --- |
| Dummy baseline | Ignores the inputs: predict the training mean score or the most frequent group. It shows what a model achieves without survey-feature information. |
| Ridge regression | Predicts a score using a weighted sum of encoded inputs, with a penalty that limits large coefficients. It is a regularized linear comparator. |
| Logistic regression | Uses a weighted sum to estimate the probability of the high group. Its name includes regression, but its task here is classification. |
| RBF-SVR / RBF-SVC | Learn nonlinear patterns through a radial-basis-function kernel. SVR predicts a score; SVC separates the two known groups. C controls the penalty for fitting errors, while gamma controls the locality of the kernel. |
| Histogram gradient boosting | Builds small decision trees sequentially to correct remaining prediction errors. It provides a nonlinear regression alternative to SVR. |
| Random Forest | Averages many randomized trees. It is part of the original notebook benchmark; the bounded OSS parameter search uses the alternatives listed above. |

The classification labels come directly from known Q11 answers, so this is supervised learning. The confusion matrix compares predictions with those known labels; no clustering creates the groups. Regression uses all score differences, while classification uses only whether the score crosses eight. A variable can help predict differences within a group without helping to separate the two groups, which is why their results and feature importances can differ.

## What each family adds beyond controls

This experiment fixes RBF-SVR for regression and balanced logistic regression for classification, then varies the input family on identical training folds. It isolates the comparison of inputs from choosing a different algorithm for each theme.

| Inputs | Count | CV RMSE | CV macro-F1 |
| --- | ---: | ---: | ---: |
| Controls only | 5 | 1.106 | 0.559 |
| Controls + language/integration | 14 | 1.002 | 0.633 |
| Controls + economic/living | 14 | 1.035 | 0.608 |
| Controls + health/discrimination | 23 | 1.009 | 0.614 |
| Integrated | 41 | **0.950** | **0.655** |

Each theme improves prediction over the controls-only comparator under this configuration. Integration leads this fixed-model validation comparison. These are predictive contributions conditional on these inputs and algorithms.

## Explain the metrics

| Term | Meaning |
| --- | --- |
| RMSE | Error in Q11 points, with larger errors receiving more weight. Lower is better. |
| R² | Reduction in squared error relative to the observed evaluation mean. It can be negative. |
| Lower precision | Of all lower predictions, how many actually scored below eight? |
| Lower recall | Of all actual scores below eight, how many were detected? |
| Macro-F1 | Average of both classes' F1 scores. Each F1 balances precision and recall. |
| ROC-AUC | Ranking of high above lower cases across thresholds. |
| Confusion matrix | Counts comparing actual groups in rows with predicted groups in columns. |

For the new classifier, lower recall is 118/172 = **68.6%**, while lower precision is 118/(118+89) = **57.0%**. Macro-F1 ranges from zero to one. Its usefulness depends on baseline performance and the intended costs of errors.

Class weights increase the influence of mistakes on a class during fitting. The score threshold controls which scores become high predictions. The actual labels keep the same Q11 cutoff.

## Reproduce model fitting

Obtain the workbook and codebook from the [Seoul Survey source](https://data.seoul.go.kr/dataList/OA-15564/F/1/datasetView.do) under its terms. Place the workbook at data/raw/seoul_survey_foreigners_2025.xlsx.

Run notebooks 00 and 01 in order to write the modeling master and training/test ID files, then:

    seoul-survey-benchmark --data-root . --outer-folds 5 --inner-folds 3
    seoul-survey-report

The benchmark also accepts another local project directory containing those processed files via --data-root. The saved run used Python 3.12 and scikit-learn 1.8.0. Dependency versions are recorded in the aggregate JSON. Exact values can vary across platforms and versions.

The experiment writes aggregate JSON atomically after finishing all evaluations. It does not serialize respondent rows, predictions or fitted models. Private data are excluded from commits. Published notebooks retain their source code, with stored outputs cleared for public distribution.

## Repository guide

| Location | Purpose |
| --- | --- |
| src/seoul_foreigners_ml/feature_sets.py | Exact inputs and common-control families |
| src/seoul_foreigners_ml/team_experiments.py | Original fixed benchmark pipelines |
| src/seoul_foreigners_ml/oss_benchmark.py | Nested selection, threshold tuning, ablations |
| src/seoul_foreigners_ml/oss_report.py | Aggregate report generator |
| notebooks/00–05 | Data audit, preparation and original thematic study |
| report/oss_benchmark.json | Aggregate execution evidence and software versions |
| report/oss_demo/ | Working local report and executed plots |
| tests/ | Metric, leakage, feature-contract and project checks |
| .github/workflows/ci.yml | Install, run tests, check notebook syntax and generate the demo |

The notebooks and older findings document the fixed benchmark. The OSS improvement study is described by this README and its separate aggregate execution record.
Files named `FINAL_REPORT_DRAFT` preserve the earlier Machine Learning course report; its course-specific submission instructions do not apply to the OSS submission.

## Limits and next experiments

The sample is self-reported, observational and drawn from one wave. Conditional missingness may reflect eligibility and response behavior. The evaluation is unweighted, so sample proportions are not estimates of population prevalence.

The reused test limits independence. Lower recall improved with lower precision and high recall. The classifier still misses 54 lower cases. Fairness and independent deployment validation remain open questions.

Useful next experiments include new-wave validation, missingness and ordinal-encoding sensitivity, subgroup errors and repeated validation for uncertainty. Feature importance measures model reliance; intervention claims require a causal identification design.

## Team participation

The existing Git history contains work from all three teammates:

| Member | Recorded work | Example commits |
| --- | --- | --- |
| Laura / Mopa | Data understanding, preprocessing, shared experiments, integration | 9ff8363, 8b716b2, 98c214a |
| Tien / 24102628DuongThuyTien | Language and integration analysis | 9fcd532, b6bf775 |
| Akari / akare02 | Economic and living analysis | d5e61c3 |

Inspect git log and each diff to verify authorship. These examples describe recorded commits. Each member should review and commit their own additional work under their own identity.

OpenAI Codex assisted with the improvement experiment, report generator, tests and documentation. Team members are responsible for reviewing and explaining the submitted work.

## Attribution and license

Our contributions include questionnaire-aware preprocessing, shared experiments, nested validation, tests and report generation. Estimators, CV, metrics and the threshold tuner come from **scikit-learn**. Algorithms are implemented through the following external libraries:

- [scikit-learn](https://scikit-learn.org/stable/), BSD-3-Clause. See [Pedregosa et al.](https://jmlr.org/papers/v12/pedregosa11a.html).
- [pandas](https://pandas.pydata.org/), BSD-3-Clause, for tabular data.
- [NumPy](https://numpy.org/), BSD-3-Clause, for numerical operations.
- [Matplotlib](https://matplotlib.org/), Matplotlib license, for figures.
- [openpyxl](https://openpyxl.readthedocs.io/), MIT, for Excel reading.
- [Jupyter](https://jupyter.org/), BSD licenses for its notebook components.
- [Seoul Metropolitan Government](https://data.seoul.go.kr/dataList/OA-15564/F/1/datasetView.do), original survey and codebook.
- [OECD subjective well-being guidelines](https://doi.org/10.1787/9789264191655-en), conceptual background.

The project code uses the [MIT license](LICENSE). The code license grants no additional rights over survey material or dependencies. Their own terms apply.

## OSS submission

The supplied notice requests a public repository URL and a source ZIP by **December 6, 2026, 23:59 Korea time**. Submit the ZIP matching the published source through e-Class. README explanations, a working demo, attribution, license and actual team Git history support the submission.
