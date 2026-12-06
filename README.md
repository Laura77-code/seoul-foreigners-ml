# Life satisfaction among foreign residents in Seoul

[![CI](https://github.com/Laura77-code/seoul-foreigners-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Laura77-code/seoul-foreigners-ml/actions/workflows/ci.yml) [![Code: MIT](https://img.shields.io/badge/code-MIT-0f766e.svg)](LICENSE)

**What helps explain satisfaction when living abroad: language, material stability, feeling accepted, or several circumstances together?**

We investigated this question using the **2025 Seoul Survey**, with 2,500 foreign-resident respondents. We built a reproducible Python research toolkit that prepares questionnaire data, compares thematic and integrated models, evaluates model selection and explains the mistakes. It predicts a **0–10 satisfaction score** and a **high/lower satisfaction group**.

The models capture useful patterns, with moderate individual predictive power. The contribution is the survey-aware preparation, controlled experiments and reproducible interpretation—not a new implementation of the learning algorithms.

**Current evidence:** test RMSE **0.993**, macro-F1 **0.696**, and **118/172** lower responses detected, with **89 false lower alerts**. The holdout had been inspected earlier, so these test results are exploratory. Nested training validation gives macro-F1 **0.690**.

**Start here:** [What the results mean](report/RESULTS_INTERPRETATION.md) · [Offline demonstration](report/oss_demo/index.html) · [Full study](docs/STUDY_GUIDE.md) · [Install and reproduce](docs/REPRODUCING.md) · [Current variables and errors](report/CURRENT_MODEL_INTERPRETATION.md) · [Verified team work](docs/CONTRIBUTIONS.md)

The demonstration opens in a browser after download; GitHub's file viewer shows HTML source. The figures below are viewable directly on GitHub. No respondent data or network connection is needed to view the saved reports.

![Survey input families and the two prediction tasks](report/oss_demo/overview.svg)

## Reading route

- [Research question and software](#research-question-and-software): what we investigated and built.
- [Current results](#current-results): accuracy, errors and their practical limits.
- [How the study works](#how-the-study-works): dataset, features, preparation, models and validation.
- [Variables, errors and interpretation](#variables-errors-and-interpretation): what the current models rely on and where they fail.
- [Conclusions and limitations](#conclusions-and-limitations): what the evidence supports.
- [Run the project](#run-the-project): public demo, tests and model-fitting route.
- [Engineering and team evidence](#engineering-and-team-evidence): decisions, contributions and repository map.
- [References and license](#references-and-license).

## Research question and software

As foreign residents studying in Korea, we began with a question from our own experience. We organized the study around two research questions:

1. **Which measured circumstances provide useful information about life satisfaction?** We investigate language/integration, economic/living conditions and health/discrimination, comparing them with shared background controls.
2. **How accurately can ML predict the score and group, and what do its mistakes reveal?** We evaluate both tasks and inspect the lower-satisfaction group's recognition rather than relying on accuracy alone.

This is supervised learning: the training targets are known survey answers. `Q11` is the regression target; `high_satisfaction = (Q11 >= 8)` is the binary target. **Lower** means Q11 below eight, including seven. This operational cutoff is a project choice, not a diagnosis or a validated definition of someone needing assistance. We did not create the groups using clustering.

### What we built

| Component | What it does |
| --- | --- |
| Shared preparation and feature inventory | Interprets codebook values, constructs inputs and enforces the same respondent split |
| Experiment toolkit | Compares fixed models, performs nested parameter/threshold selection and isolates input-family comparisons |
| Frozen-model audit | Reproduces the saved final metrics and aggregates current importance and errors without retuning |
| Offline reporting tools | Generate figures, tables and connected HTML explanations from aggregate evidence |
| Automated verification | Checks scientific contracts, packaging, notebook syntax and documentation on Windows/Linux |

The [technical decision record](docs/PROJECT_DECISIONS.md) links each difficulty and resolution to implementation evidence. Scikit-learn provides the estimators and core ML operations; our code orchestrates the study around them.

## Current results

The final training-selected configurations are **histogram gradient boosting for regression** and a **balanced RBF-SVC with a training-CV decision cutoff for classification**.

| Metric | Outer validation: mean ± fold SD | Final configuration on reused test, n=500 |
| --- | ---: | ---: |
| Regression RMSE, Q11 points ↓ | 0.952 ± 0.034 | **0.993** |
| Regression MAE, Q11 points ↓ | 0.713 ± 0.027 | **0.705** |
| Regression R² ↑ | 0.287 ± 0.025 | **0.240** |
| Classification macro-F1 ↑ | 0.690 ± 0.011 | **0.696** |
| Lower recall ↑ | 67.2% ± 6.0 percentage points | **68.6%** |
| Lower precision ↑ | 56.8% ± 2.4 percentage points | **57.0%** |
| Classification accuracy ↑ | 70.9% ± 1.4 percentage points | **71.4%** |
| Classification ROC-AUC ↑ | 0.767 ± 0.016 | **0.753** |

**Evaluation context matters.** Outer CV evaluates the whole selection procedure; each fold can select a different model. The test evaluates the configuration selected using all 2,000 training respondents. Fold SD describes variation between folds, not a confidence interval. The 500 test respondents had been inspected in earlier development: their results are exploratory, not fresh external confirmation.

The regressor is 0.705 Q11 points away on average in absolute error. R²=0.240 means about 24% less squared error than predicting the evaluation sample's own mean; it is not 24% accuracy or a causal explanation of well-being.

![Current classifier confusion counts and metrics](report/oss_demo/final_classification.png)

The classifier detects **118 of 172** lower responses and misses **54**. It also marks **89 high responses as lower**, so only 118/207 lower predictions are correct. Always predicting high would achieve 65.6% test accuracy and zero lower recall.

The current numerical evidence is in [oss_benchmark.json](report/oss_benchmark.json) and [current_model_audit.json](report/current_model_audit.json). The complete model-context comparison is [secondary diagnostic material](report/oss_demo/comparison.html): the classification operating point is more balanced, while regression has no demonstrated improvement over the fixed integrated SVR.

### What do these results actually mean?

**Our measured circumstances contain complementary information.** In the same-fold, fixed-SVR comparison, combining the themes reduces mean fold RMSE by **14.1% relative to controls alone** and **5.2% relative to language/integration**, the strongest individual family. The combined measurements help beyond language and belonging alone. This is evidence about prediction with these inputs, not proof that each theme has an independent causal effect. It also does not mean Korean fluency is the single determinant: that family includes belonging and neighborhood connections.

**The regressor approximates common scores better than the extremes.** Although **74.2%** of predictions are within one Q11 point, the 0–6 and ten bands represent **15.8% of respondents but 56.3% of total squared error**. It overestimates the low band and underestimates ten. An average MAE of 0.705 therefore does not mean equally good predictions for everyone; it hides a weakness in recognizing the full range of satisfaction.

**The classifier identifies a meaningful pattern with a costly tradeoff.** It detects about two thirds of lower responses, but **43.0% of its lower predictions are false alerts**. Scores seven/eight have a **33.5%** mistake rate, versus **18.9%** for other scores. The difficulty is concentrated around our chosen label boundary even after accounting for group size. These labels cannot automatically identify who needs assistance.

**The two tasks reveal different limits, rather than competing explanations.** Exact-score prediction struggles at the extremes; group prediction struggles near the cutoff. Health, Korean proficiency and belonging are signals used by the models. Their permutation rankings do not establish causes, direction of influence or intervention priorities. The [full interpretation](report/RESULTS_INTERPRETATION.md) connects the evidence to each research question and explains the remaining uncertainty.

## How the study works

![Source-backed preparation, training and evaluation process](report/oss_demo/workflow.svg)

The diagram follows the saved split and model-selection implementation. Its [editable source and pinned code references](docs/diagrams/study_workflow.json) are included. The detailed [study guide](docs/STUDY_GUIDE.md) explains every stage and assumption.

### Dataset and audit

The local workbook has **2,500 unique respondents, 157 original columns and no missing Q11 answers**. All columns are stored numerically, but many are nominal or ordered survey codes. We inspected the Korean codebook, duplicates, target distribution, missingness, valid ranges, skewness and outliers before modeling. The average Q11 is 7.768 and 65.52% of responses are at least eight.

Missingness can reflect question routing or non-applicability; its reason cannot be inferred for every person. DQ2/DQ3 each have 789 missing entries in the audit. We retained respondents and represented missingness explicitly instead of treating every blank as corrupted data.

### Why these themes and variables?

The themes organize social connection, material circumstances and health-related barriers, following questionnaire meaning rather than the best test correlations. They can overlap conceptually. Each thematic model includes the same five controls.

| Family | Theme-specific inputs | Examples |
| --- | ---: | --- |
| Language/integration | 9 | Q19 community connections, Q20 belonging, combined Korean skills |
| Economic/living | 9 | Occupation, employment type, income brackets, education, housing and costs |
| Health/difficulties/discrimination | 18 | Q15 health, 12 Q6 difficulty items, five Q24 discrimination items |
| Shared controls, counted once | 5 | Nationality, visa/residence status, sex as recorded, age and logged residence duration |

The integrated input count is **9 + 9 + 18 + 5 = 41**: nine nominal, 27 ordinal and five numeric inputs before one-hot columns and missingness indicators. The thematic counts including controls are 14, 14 and 23. [feature_sets.py](src/seoul_foreigners_ml/feature_sets.py) is the exact executable inventory; the [full interpretation report](report/CURRENT_MODEL_INTERPRETATION.md) gives English meanings and codes for all 41 inputs.

We exclude ID, Q11 and its derived label, weights as predictors, and proximal satisfaction/happiness items Q4, Q10 and Q14. The latter are excluded to keep the research focused on the selected circumstances; they are not automatically leakage in every possible application. We do not use PCA or automated test-based feature selection.

### Cleaning, transformations and encoding

| Decision | Implementation and reason |
| --- | --- |
| Special survey codes | Eligible Q6/Q24 code 9 becomes missing because it means non-applicability/non-use. Valid Q11=9 remains unchanged. |
| Age and duration | `age = 2025 - SQ3`; residence months combine `12*SQ4_1 + SQ4_2`. |
| Language composite | Average Q1_1–Q1_4 and rescale 1–5 to 0–10 using `(mean - 1)/4*10`. This is self-report, not a language test. |
| Skewed quantities | Residence duration, deposit and rent use `ln(1+x)`. This compresses large values and preserves valid zeros. Housing amounts use 10,000 KRW units. |
| Nominal inputs | Missing sentinel `-1`, then one-hot encoding with unseen categories ignored. |
| Ordinal/numeric inputs | Fitting-row median, missingness indicators and StandardScaler inside the pipeline. |
| Outlier review | IQR flags prompt inspection; valid extreme respondents are not automatically removed. |

For example, `log1p(0)=0`, `log1p(10)≈2.398` and `log1p(100)≈4.615`: large values get compressed, while order remains. This does not guarantee normality or better predictions. One-hot income brackets avoid interpreting their category codes as equally spaced money. Retaining ordinal codes as numeric inputs is a modeling choice that warrants sensitivity analysis.

Higher Q15 means better health; higher valid Q6/Q24 ratings mean greater difficulty/discrimination. Scaling does not reverse those meanings. An imputed median is a computational replacement, not a claim about the person's true answer. Indicators preserve the information that a response was missing.

### Models, split and validation

The common 80/20 split uses seed 42 and stratifies by `high_satisfaction`: **2,000 train** with 65.50% high and **500 test** with 65.60% high. Saved IDs enforce unique, disjoint partitions covering the sample.

The original thematic notebooks compare Dummy, linear/logistic, RBF-SVM and Random Forest candidates. The current bounded search tests **11 regression configurations** across RBF-SVR, Ridge and histogram gradient boosting, and **14 classification configurations** across RBF-SVC/logistic regression with balanced or unweighted penalties.

Five outer training folds assess the complete procedure. Each uses 1,600 fitting rows and 400 outer validation rows. Three inner folds choose settings; classification then chooses among 51 decision-score cutoffs by inner macro-F1. Outer validation rows are excluded from that fold's selection. Learned medians, categories and scaling are fitted within each fitting fold.

The final regressor uses `max_leaf_nodes=15`, `l2_regularization=1`. The final SVC uses `C=1`, `gamma="scale"`, `class_weight="balanced"` and decision cutoff **−0.04168**. That cutoff acts on an SVC score, not a probability, and does not change the Q11 label boundary at eight.

Ridge limits large linear coefficients. RBF-SVMs learn nonlinear patterns through a similarity kernel; C controls fitting penalties and gamma controls locality. Boosting adds trees to improve residual prediction. The [full model/search explanation](docs/STUDY_GUIDE.md#9-models-and-model-selection-decisions) includes the complete settings.

## Variables, errors and interpretation

### What the themes add

Holding the algorithm and folds fixed isolates the input-family comparison from switching estimators between themes. Regression uses RBF-SVR; classification uses balanced logistic regression.

| Inputs | CV RMSE ↓ | CV macro-F1 ↑ |
| --- | ---: | ---: |
| Controls only | 1.106 | 0.559 |
| Controls + language/integration | 1.002 | 0.633 |
| Controls + economic/living | 1.035 | 0.608 |
| Controls + health/difficulties | 1.009 | 0.614 |
| Integrated | **0.950** | **0.655** |

Each family adds predictive information beyond the five controls under these configurations, and integration performs best among these input sets. Input counts differ and the themes overlap, so this is not a unique causal contribution or a remove-one-theme experiment. The integrated logistic macro-F1 of 0.655 is distinct from the selected procedure's 0.690 because it uses a different fixed estimator and operating point. A weaker economic-family score does not establish that economic circumstances are unimportant; it describes the particular measurements, coding and model used here.

### What individual inputs contribute

For conditional interpretation, we freeze the current settings/cutoff, refit on 1,600 original training rows and shuffle each original input 20 times on the same other 400 training rows. Regression importance is the increase in RMSE; classification importance is the decrease in macro-F1. Shuffling before preprocessing disrupts both the answer and its missingness pattern.

Self-rated health has the highest mean importance in both current refits: **0.0512 RMSE points** and **0.0183 macro-F1**. Korean proficiency is second in regression; Seoul belonging is second in classification, at 0.0151. The classifier ordering gap is small relative to shuffle variation, so it does not establish a definitive ranking.

These 400 rows had contributed to the earlier selection using all 2,000 training respondents. The audit is therefore conditional exploratory model interpretation, not independent validation. Correlated predictors can share information. Importance shows reliance, not causal effects, direction of influence or policy priority.

### Where predictions fail

![Current model errors by actual satisfaction score](report/oss_demo/current_errors.png)

**39 of 54 missed lower responses have Q11=7; 72 of 89 false lower alerts have Q11=8.** Those scores are common, so compare rates as well as counts. Regression overestimates the 0–6 band by 1.495 points on average and underestimates ten by 1.656 points. The score-eight group has MAE 0.380; score ten has MAE 1.656. The aggregate [error tables](report/CURRENT_MODEL_INTERPRETATION.md#where-the-current-models-make-mistakes) show denominators and prediction direction.

### Why can regression and classification produce different conclusions?

> Regression predicts the full score; classification separates scores below eight from scores of eight or higher. A variable can help with exact scores without helping as much at the boundary. We also use different estimators and metrics, so their rankings can differ without contradiction. Neither ranking proves causation.

An example from our data: among 21 respondents who answered ten, the regressor averages **8.344**, while the separate classifier correctly labels **19 as high**. Exact-score error can be large while group recognition succeeds. The classifier is not created by thresholding regression predictions. In the current audit, both tasks actually rank health first; the old slide's different first-place features describe the earlier benchmark. [Why are regression and classification different in the conclusion?](report/CURRENT_MODEL_INTERPRETATION.md#why-are-regression-and-classification-different-in-the-conclusion) explains the distinction using the current results.

### Reading the metrics

**Recall** asks how many actual lower responses were detected: 118/172=68.6%. **Precision** asks how many lower predictions were correct: 118/207=57.0%. **F1** is their harmonic mean for one class; **macro-F1** averages both class F1 scores equally. We select with macro-F1 because accuracy can favor the majority and recall alone can reward predicting everyone as lower. Values toward one are better, but usefulness depends on the error costs and baselines. ROC-AUC measures score ranking across cutoffs, not accuracy at the selected cutoff.

## Conclusions and limitations

**Several measured aspects of settling in provide complementary predictive information.** Language/integration is the strongest individual family in the specified matched-fold study, while the integrated input set performs best. Current permutation reliance also highlights health, language skills and belonging. These are sample-level predictive findings, not a causal explanation of satisfaction.

**Our answer is therefore multidimensional, with a clear boundary on what we can infer.** Combining measured circumstances helps predict satisfaction, but the information and models are insufficient for dependable individual screening. The low/upper-score regression errors and near-boundary classification mistakes explain that limit concretely. The [results interpretation](report/RESULTS_INTERPRETATION.md) gives the complete answers to both research questions.

The models leave substantial individual uncertainty. The classifier improves the balance of errors at the selected operating point, but produces false alerts; its ROC-AUC changes little from the fixed benchmark. Regression tuning did not establish improvement over fixed integrated SVR. The reused test, one self-reported cross-sectional wave, unweighted evaluation, conditional missingness and absence of a subgroup fairness audit limit generalization. Fresh-wave validation, repeated interpretation and encoding/missingness sensitivity are useful next studies.

## Run the project

Use **Python 3.12** and follow the [platform-specific environment setup](docs/REPRODUCING.md). From an activated environment in the repository root:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install --no-deps .
python -m pip check
seoul-survey-build
python -m pytest -q
```

Open `report/oss_demo/index.html`. The build reads saved aggregate evidence, not respondent data, and generates the complete offline demonstration with local fonts. To write elsewhere: `seoul-survey-build --output build/demo`. The [installation guide](docs/REPRODUCING.md) also covers module entry points, source-data access, notebook order, fitting, auditing and documentation checks.

For model fitting, obtain the original workbook separately under the provider's terms. The public dataset test is skipped without it. CI verifies the public software on Windows/Linux; it does not execute the private-data notebooks. The clean numerical audit reproduced all final test metrics exactly, with a 1e-8 tolerance guard and identical confusion counts.

## Engineering and team evidence

The repository contains a reusable Python package, six research notebooks, command entry points, pinned dependencies, scientific-contract tests and reproducible report builders. [Technical decisions](docs/PROJECT_DECISIONS.md) link concrete difficulties to their solutions. [Verified contributions](docs/CONTRIBUTIONS.md) link Laura's common preparation/integration, Tien's language analysis and Akari's economic analysis to their actual commits. Git records development from October through December; it does not establish hours worked or equal workload.

```text
src/seoul_foreigners_ml/    Reusable toolkit, report builders and packaged assets
notebooks/                 Audit, preparation and original fixed-model study
report/                    Canonical aggregate evidence and current reports
docs/                      Detailed study, reproduction, decisions and team record
docs/archive/              Labeled historical snapshots and course drafts
tests/, scripts/           Verification and compatibility commands
data/, results/, figures/  Instructions and ignored local analysis outputs
```

See the [repository map](docs/REPOSITORY_MAP.md) and [documentation index](docs/README.md). The archive is secondary provenance, not current submission instructions. Duplicate draft artifacts and unused source stubs have been removed from the working tree while remaining in Git history.

**Implementation boundaries and assistance:** our work defines preparation, feature contracts, experimental orchestration, audits, interpretation and reporting. Scikit-learn supplies the learning/preprocessing/search algorithms. Codex assisted with the OSS extension, checks, visual assets and documentation; the team is responsible for reviewing and explaining the submission. See [contribution and assistance details](docs/CONTRIBUTIONS.md).

## References and license

Data and conceptual sources: [Seoul Survey](https://data.seoul.go.kr/dataList/OA-15564/F/1/datasetView.do), [OECD subjective well-being guidelines](https://doi.org/10.1787/9789264191655-en), and [Diener et al.](https://doi.org/10.1207/s15327752jpa4901_13). The latter's multi-item scale is distinct from Q11; these references do not validate our cutoff or metrics.

Software: [scikit-learn / Pedregosa et al.](https://jmlr.org/papers/v12/pedregosa11a.html), pandas, NumPy, SciPy, Matplotlib, openpyxl, Jupyter, pytest and threadpoolctl. The [full reference list](docs/STUDY_GUIDE.md#21-references-attribution-and-license) identifies their roles and licenses. [Visual provenance](docs/DESIGN.md) credits Archify and the two OFL-licensed fonts.

Project code: **[MIT](LICENSE)**. Survey material, fonts and dependencies retain their own terms. [CITATION.cff](CITATION.cff) provides citation metadata; [CONTRIBUTING.md](CONTRIBUTING.md) describes the workflow. The [release verification record](report/RELEASE_VALIDATION.md) documents the scope of the checks. OSS submission consists of this public repository URL and the source ZIP of the same commit.
