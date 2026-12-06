# Detailed study guide: life satisfaction in Seoul

[![CI](https://github.com/Laura77-code/seoul-foreigners-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Laura77-code/seoul-foreigners-ml/actions/workflows/ci.yml)
[![MIT code license](https://img.shields.io/badge/code-MIT-green.svg)](../LICENSE)

**What actually makes someone feel satisfied with life in a foreign country: language, financial stability, feeling accepted, or a combination?**

As foreign residents studying in Korea, we started with this question from our own experience. We used the **2025 Seoul Survey** to investigate how language and integration, economic and living conditions, and health and discrimination relate to reported life satisfaction. We then built supervised models to predict both a satisfaction score and a satisfaction group.

This repository contains the research workflow: raw-data inspection, questionnaire-code auditing, feature construction, shared preprocessing, thematic experiments, integrated modeling, nested validation, error analysis, tests and reproducible reports. The software is written in Python and uses scikit-learn's implementations of the learning algorithms.

The current integrated classifier achieves **0.690 mean outer-validation macro-F1**. On the previously inspected 500-person test set, it detects **118 of 172 lower-satisfaction responses**, with **0.696 macro-F1**. The final regressor has **0.993 test RMSE**, **0.705 MAE** and **0.240 R²**. These are useful but moderate predictive results, with substantial remaining errors. The test comparison is exploratory because the same respondents were inspected during earlier development.

[Project overview](../README.md) · [Documentation map](README.md) · [Reproduction](REPRODUCING.md)

## Contents

1. [Research questions and project objective](#1-research-questions-and-project-objective)
2. [The dataset and our initial audit](#2-the-dataset-and-our-initial-audit)
3. [Defining the two prediction tasks](#3-defining-the-two-prediction-tasks)
4. [Choosing the themes and the 41 inputs](#4-choosing-the-themes-and-the-41-inputs)
5. [Cleaning and constructing the features](#5-cleaning-and-constructing-the-features)
6. [Creating a common train/test split](#6-creating-a-common-traintest-split)
7. [Encoding, imputation and scaling inside pipelines](#7-encoding-imputation-and-scaling-inside-pipelines)
8. [Exploring the thematic questions](#8-exploring-the-thematic-questions)
9. [Models and model-selection decisions](#9-models-and-model-selection-decisions)
10. [Nested validation and threshold selection](#10-nested-validation-and-threshold-selection)
11. [Evaluation metrics in plain English](#11-evaluation-metrics-in-plain-english)
12. [Results: what each theme contributes](#12-results-what-each-theme-contributes)
13. [Results: integrated regression](#13-results-integrated-regression)
14. [Results: integrated classification](#14-results-integrated-classification)
15. [Current-model variables and errors](#15-current-model-variables-and-errors)
16. [Answering our research questions](#16-answering-our-research-questions)
17. [Limitations and next steps](#17-limitations-and-next-steps)
18. [Run the software and reproduce the study](#18-run-the-software-and-reproduce-the-study)
19. [Repository structure and quality checks](#19-repository-structure-and-quality-checks)
20. [Development history and team contributions](#20-development-history-and-team-contributions)
21. [References, attribution and license](#21-references-attribution-and-license)

## 1. Research questions and project objective

We organized the study around two questions:

1. **Which measured circumstances are associated with life satisfaction and provide useful predictive information?** We investigate language and integration, economic and living conditions, and health and discrimination. We also ask what these themes contribute beyond shared background information.
2. **How accurately can machine learning predict life satisfaction?** We examine both the original score and a binary satisfaction group, using benchmarks, cross-validation and an analysis of the mistakes.

The objective is to evaluate prediction from survey responses and understand which measured information helps the models. The classification task identifies responses with **Q11 below eight**, including people who answered seven. This is an operational project label; it is not a diagnosis or a validated definition of someone who needs assistance.

The study is observational. It can show associations and predictive contributions, but it cannot establish that increasing language proficiency, income or belonging would cause a particular increase in satisfaction.

### The workflow

```text
2025 Seoul Survey: 2,500 respondents, 157 original columns
    |
    +-- Notebook 00: audit data, codebook, targets and missingness
    +-- Notebook 01: recode special values and construct features
    |
    +-- Fixed respondent split: 2,000 training / 500 test
            |
            +-- Training: language, economic and health investigations
            +-- Training: combine 41 inputs and compare models
            +-- Training: nested parameter and threshold selection
            |
            +-- Refit selected pipelines on 2,000 training rows
            +-- Evaluate the same 500 previously inspected test rows
            +-- Export aggregate evidence and explain results and errors
```

The thematic notebooks establish the original controlled benchmark. The current integrated selection procedure and common-controls comparisons are implemented in [oss_benchmark.py](../src/seoul_foreigners_ml/oss_benchmark.py). They extend that research workflow while retaining the same targets, respondent split and feature definitions.

## 2. The dataset and our initial audit

We use the foreign-resident component of the **2025 Seoul Survey**, provided by the Seoul Metropolitan Government. The local workbook contains survey responses and a Korean `코드북` worksheet explaining question meanings and category codes. See [data-access instructions](../data/raw/README.md).

| Audit item | Finding |
| --- | --- |
| Respondents | 2,500 |
| Original columns | 157 |
| Respondent IDs | Unique |
| Exact duplicate rows | None detected |
| Storage types | 111 integer and 46 floating-point columns |
| Main questionnaire groups | Q1 through Q31, plus screening/background items |
| Main outcome | Q11: overall life satisfaction, 0–10 |
| Missing Q11 answers | None |

Although every original column is stored numerically, many numbers are **category codes**. For example, a nationality code identifies a category; the numerical distance between two codes has no meaningful interpretation. We used the codebook, rather than storage dtype, to choose how each variable enters the models.

### What the audit involved

Notebook 00 checks dimensions, IDs, duplicates, types, target distribution, missingness and preliminary associations. Notebook 01 reviews valid ranges, special response codes, skewness and potential outliers. We retain the raw workbook and write derived files separately.

Missingness differs greatly between questions. Some questions apply only to certain respondents or allow multiple response slots, so an empty field can reflect questionnaire routing or non-applicability. This does **not** prove that every missing value has the same cause. We checked the question meaning before deciding how to represent missingness.

For example, employment-related DQ2 and DQ3 each have 789 missing entries in the audited data, about 31.6%. This is consistent with conditional questionnaire logic, but the count alone cannot establish why any particular respondent left an answer missing.

### The target distribution

The average Q11 score is approximately **7.768**. Scores are concentrated toward the upper part of the scale:

| Q11 score | Respondents | Percentage |
| ---: | ---: | ---: |
| 0 | 1 | 0.04% |
| 1 | 0 | 0.00% |
| 2 | 1 | 0.04% |
| 3 | 4 | 0.16% |
| 4 | 11 | 0.44% |
| 5 | 78 | 3.12% |
| 6 | 198 | 7.92% |
| 7 | 569 | 22.76% |
| 8 | 1,036 | 41.44% |
| 9 | 506 | 20.24% |
| 10 | 96 | 3.84% |

This concentration matters for evaluation: a classifier can achieve apparently respectable accuracy simply by predicting the more common high-satisfaction group. The audit is documented in [the data-understanding findings](archive/thematic_findings/00_data_understanding.md).

## 3. Defining the two prediction tasks

### Regression: predict the score

The regression target is the original **Q11 score**. A prediction such as 7.6 estimates the respondent's reported satisfaction on the 0–10 scale. We evaluate how far predictions are from the actual answers.

### Classification: predict the group

We construct the label directly from the known Q11 answer:

```python
high_satisfaction = (Q11 >= 8).astype(int)
# 0: lower satisfaction, Q11 < 8
# 1: high satisfaction, Q11 >= 8
```

There are **862 lower responses (34.48%)** and **1,638 high responses (65.52%)**. Eight is the project's explicit definition of the high group, not a cutoff discovered by optimizing test performance or an externally validated risk threshold.

Both tasks are **supervised learning**: each training respondent already has a known target. We did not use clustering to invent groups. A confusion matrix is a table comparing predicted groups with these known labels.

### Why use both tasks?

Regression retains differences across the whole score scale. Classification focuses on the boundary between two groups and makes under-detection of the smaller group easier to inspect.

For example, a change from a predicted score of nine to eight affects regression error but can leave the classification group unchanged. A change from seven to eight crosses the group boundary. Therefore, the tasks can favor different models and different predictors.

## 4. Choosing the themes and the 41 inputs

We divided the questionnaire into interpretable domains that match our research question and the meaning of the survey items:

| Theme | Reason for investigating it | Theme-specific inputs |
| --- | --- | ---: |
| Language and integration | Communication, community connection and belonging describe social aspects of settling in. | 9 |
| Economic and living conditions | Work, income, education and housing describe material circumstances. | 9 |
| Health and discrimination | Health, practical difficulties and unfair treatment describe other barriers and resources. | 18 |
| Shared background controls | Nationality, visa/residence status, sex as recorded, age and residence duration provide common background information. | 5 |

These are research groupings based on questionnaire content. They are not clusters learned from data, and they do not imply that the domains are independent or exhaustive. Shared controls help make comparisons consistent, although they do not eliminate confounding.

The integrated model uses **9 + 9 + 18 + 5 = 41 inputs**. The controls are included once. Each thematic model includes its own inputs plus those same five controls: 14 language inputs, 14 economic inputs and 23 health inputs.

### Exact feature inventory

| Group | Variables | Representation |
| --- | --- | --- |
| Shared controls | `SQ1`, `SQ2`, `SQ7` | Nominal: nationality, visa/residence status, sex as recorded |
| Shared controls | `age`, `months_in_korea_log1p` | Numeric derived features |
| Language/integration | `Q19_1`–`Q19_4` | Ordered community-connection items |
| Language/integration | `Q20_1`–`Q20_4` | Ordered belonging items: Korea, Seoul, neighborhood, country of origin |
| Language/integration | `korean_proficiency_10` | Composite of four language skills |
| Economic/living | `DQ1`, `DQ2`, `DQ3` | Nominal encoding of employment-related categories and income brackets |
| Economic/living | `DQ4_1` | Ordered educational attainment |
| Economic/living | `DQ4_2` | Nominal education completion/status |
| Economic/living | `SQ5`, `SQ6` | Nominal housing type and tenure |
| Economic/living | `SQ6_1_log1p`, `SQ6_2_log1p` | Logged deposit and monthly rent |
| Health/discrimination | `Q15` | Ordered self-rated health |
| Health/discrimination | `Q6_1`–`Q6_12` | Ordered daily-difficulty items |
| Health/discrimination | `Q24_1`–`Q24_5` | Ordered discrimination items |

The integrated inventory contains **9 nominal, 27 ordinal and 5 numeric inputs**. One-hot encoding and missingness indicators make the transformed matrix wider than 41 columns. Its width depends on the fitting data. The executable definitions are in [feature_sets.py](../src/seoul_foreigners_ml/feature_sets.py). The [current interpretation report](../report/CURRENT_MODEL_INTERPRETATION.md) names all 41 inputs in English alongside their exact codes and measured importances.

The codebook's valid directions differ: higher Q15 means better self-rated health, while higher Q6 and Q24 ratings mean greater difficulty and discrimination. We retain their valid original ordering; standardization does not reverse a scale. The themes can overlap conceptually: for example, Q6_1 is language difficulty, grouped with the other daily-difficulty items rather than treated as an independent domain.

### Why not use all 157 columns?

We exclude respondent ID, Q11 and its derived label from predictors. Including Q11 while predicting its own class would directly reveal the answer.

We also exclude Q4, Q10 and Q14 satisfaction/happiness items from the core study because they measure concepts close to the outcome. Such variables are not automatically leakage in every application, but including them would change our research question and could make prediction less informative about the chosen circumstances.

Survey-weight columns are excluded as predictors. Sparse response slots and out-of-scope questions are not automatically added. We avoid using a derived feature together with all its original components merely to duplicate information. No PCA, clustering or automated selection of the best test-correlated questions is used to construct the 41-input inventory.

## 5. Cleaning and constructing the features

### 5.1 Recode non-applicable answers

In selected Q6 difficulty and Q24 discrimination items, **9 means non-applicability or non-use**, rather than an unusually high response on the valid scale. Keeping it as nine would assign a false numerical meaning to the answer.

| Item | Number of special-code responses recoded |
| --- | ---: |
| Q6_2 | 1,315 |
| Q6_6 | 80 |
| Q6_8 | 405 |
| Q6_10 | 27 |
| Q24_3 | 91 |
| Q24_4 | 85 |
| Q24_5 | 217 |

These values become `NaN`; respondents are retained. We do not globally replace nine in every column: Q11=9 is a valid satisfaction score. The handling is specific to the codebook meaning of each item.

### 5.2 Construct age and residence duration

```python
age = 2025 - SQ3
months_in_korea = SQ4_1 * 12 + SQ4_2
```

SQ3 records birth year. Combining residence years and months provides one duration variable. The model uses age in place of birth year and logged total months in place of the separate duration components.

### 5.3 Combine Korean language skills

Q1_1 through Q1_4 describe four language skills. Notebook 01 computes their row-wise mean and linearly rescales the original 1–5 scale to 0–10:

```python
skill_mean = df[["Q1_1", "Q1_2", "Q1_3", "Q1_4"]].mean(axis=1)
korean_proficiency_10 = (skill_mean - 1) / 4 * 10
```

For illustration, a mean skill score of three becomes five. This is a rescaling of self-reported skills, not a separately administered proficiency test. Pandas' mean uses available answers; if every component is missing, the composite remains missing and is handled by the pipeline.

### 5.4 Log-transform skewed numeric features

Residence duration, housing deposit and monthly rent show positive skew. The audited skewness values are approximately **1.999**, **5.175** and **2.568**, respectively. We construct:

```python
months_in_korea_log1p = np.log1p(months_in_korea)
SQ6_1_log1p = np.log1p(SQ6_1)  # housing deposit
SQ6_2_log1p = np.log1p(SQ6_2)  # monthly rent
```

`log1p(x)` means **ln(1+x)**, using the natural logarithm. It compresses large values while preserving order and keeping valid zero values finite: zero becomes zero, ten becomes about 2.398, and one hundred becomes about 4.615. These are illustrative values, not respondent records.

Housing amounts are recorded in **10,000 KRW units**. The transformation is applied to those recorded values. We do not log-transform Q11, category identifiers or all features indiscriminately. A log transform can reduce the influence of extreme magnitudes; it does not guarantee normality or improved prediction. Standardization is a separate later operation.

### 5.5 Review outliers without deleting valid respondents

IQR-based checks flagged 40 age values, 96 residence-duration values, 273 deposit values and 44 rent values. Counts are variable-specific and can overlap. An IQR flag is not proof of a data-entry error, so we did not automatically remove these respondents. The modeling master retains all 2,500 respondents.

The early audit and representation choices used the survey wave as exploratory material. Learned imputers, category vocabularies and scalers are subsequently fitted within training folds. See [Notebook 01](../notebooks/01_preprocessing.ipynb) and the [methodology change log](methodology/change_log.md) for the recoding history.

## 6. Creating a common train/test split

Notebook 01 uses scikit-learn's `train_test_split`, with `test_size=0.20`, `random_state=42` and `stratify=high_satisfaction`. Stratification preserves approximately the same proportion of the two target groups. It does not stratify separately by nationality, sex or each individual Q11 value.

| Partition | Total | Lower group | High group | High proportion |
| --- | ---: | ---: | ---: | ---: |
| Full sample | 2,500 | 862 | 1,638 | 65.52% |
| Training | 2,000 | 690 | 1,310 | 65.50% |
| Test | 500 | 172 | 328 | 65.60% |

We save respondent IDs locally and reuse the same partitions for every theme and both tasks. Checks require unique IDs, zero train/test overlap and complete coverage of the original sample. A fixed split prevents differences in evaluation respondents from being mistaken for differences between feature families.

The test respondents are excluded from model fitting and this extension's parameter/threshold selection. **Their results had already been inspected during earlier team work**, so they are a reused exploratory holdout. We do not describe them as an untouched external validation sample.

## 7. Encoding, imputation and scaling inside pipelines

The shared implementation uses a `ColumnTransformer` and a scikit-learn `Pipeline`. The transformer sends each input through the appropriate preprocessing steps, then the estimator learns from the resulting matrix.

| Input type | Missing-value handling | Encoding/scaling |
| --- | --- | --- |
| Nominal | Fill missing entries with the distinct sentinel `-1` | One-hot encoding; unseen categories ignored |
| Ordinal | Median from the fitting rows; add missingness indicators | Retain ordered numeric codes, then standardize |
| Numeric | Median from the fitting rows; add missingness indicators | Standardize, including constructed log features |

### Why these choices?

**One-hot encoding** creates a separate column for each observed nominal category. Housing categories A, B and C can be represented as `[1,0,0]`, `[0,1,0]` and `[0,0,1]`. The model is not told that category C is three times category A.

DQ3 income brackets are also one-hot encoded. This avoids pretending that bracket codes are equally spaced monetary amounts, although it gives up an explicit ordering. An ordinal alternative is a future sensitivity experiment.

**Median imputation** fills an absent ordered/numeric answer with the fitting sample's middle observed value. A **missingness indicator** marks whether an entry was originally absent. The imputed number is a computational replacement, not a claim about the respondent's actual answer. `SimpleImputer(add_indicator=True)` adds indicators for features that are missing during fitting.

**StandardScaler** centers an input using the fitting mean and divides by the fitting standard deviation. It helps prevent units such as age versus rent from dominating scale-sensitive methods. It does not change a feature into a probability or remove its outliers.

### Preventing leakage

Every fitting fold learns its own medians, category vocabulary, means and scales. Its validation rows only call `transform`. The selected final pipeline is refit on the 2,000 training rows before the test rows are transformed and scored.

For example, the age median in an outer fitting fold must be learned from those 1,600 rows, not all 2,500 respondents. Otherwise, validation or test information would influence training.

The authoritative modeling implementation is [team_experiments.preprocessing](../src/seoul_foreigners_ml/team_experiments.py). Notebook 01 also contains an earlier demonstration preprocessor and schema; the executed modeling pipelines use the explicit nominal-missing category and numeric indicators described here.

## 8. Exploring the thematic questions

Before integration, notebooks 02–04 investigate each theme using the same targets, split and benchmark settings. Their descriptive work includes a feature audit, missing percentages, category counts and associations with Q11.

For nominal features, the notebooks compare category-level counts and mean Q11 values. Their reported mean ranges use categories with at least 15 observations, reducing the chance that a tiny group dominates the summary. This rule does not make comparisons causal or statistically significant.

For ordered/numeric features, the thematic notebooks calculate **Spearman correlation**, a rank-based measure of monotonic association. A positive value means that higher values of one variable tend to accompany higher values of the other. It does not measure causation or capture every nonlinear relationship. The earlier raw audit also examined ordinary numeric correlations; category-code correlations require particular caution.

| Investigation | What we examined | How it informed the project |
| --- | --- | --- |
| Language/integration | Composite language skills, community connections, place-related belonging and shared controls | Tested whether social and linguistic information helps prediction |
| Economic/living | Employment categories, income brackets, education, housing tenure/type and logged amounts | Required separating category codes from genuine quantities |
| Health/discrimination | Self-rated health, 12 difficulty items and five discrimination items | Exposed the importance of valid-scale direction and non-applicability codes |

The original thematic notebooks compare Dummy, linear/logistic, RBF-SVM and Random Forest models. Their fixed-benchmark results remain in the [findings](archive/thematic_findings/RESULTS_SUMMARY.md). The current same-algorithm family comparison in Section 12 addresses which inputs add predictive information without switching algorithms between themes.

## 9. Models and model-selection decisions

We use several model families because a linear relationship, a smooth nonlinear relationship and tree-based interactions impose different assumptions. All estimators are provided by scikit-learn; our work defines the survey representation, experimental protocol and analysis around them.

| Model | How it works, simply | Role in this project |
| --- | --- | --- |
| Dummy mean / majority | Ignores inputs and predicts the training mean score or most frequent group | Original no-information benchmarks |
| Linear regression | Predicts a score using a weighted sum of processed inputs | Original linear regression benchmark |
| Ridge regression | Adds a penalty limiting large linear coefficients | Regularized regression candidate in the integrated search |
| Logistic regression | Converts a weighted sum into an estimated probability of the high group | Classification candidate, despite the word regression in its name |
| RBF-SVR | Uses a radial-basis-function kernel to predict scores through nonlinear patterns | Regression candidate and fixed family-comparison model |
| RBF-SVC | Uses an RBF kernel to learn a nonlinear boundary between known groups | Classification candidate and final selected classifier |
| Random Forest | Combines many randomized decision trees | Original thematic and integrated benchmark |
| Histogram gradient boosting | Adds small trees sequentially to improve remaining prediction errors | Regression candidate and final training-selected regressor |

### What the integrated search actually tests

| Task | Candidate | Settings searched |
| --- | --- | --- |
| Regression | RBF-SVR | C = 1, 10, 30; gamma = scale, 0.01; epsilon = 0.1 |
| Regression | Ridge | alpha = 1, 10, 100 |
| Regression | Histogram gradient boosting | max_leaf_nodes = 7, 15; l2_regularization = 1; seed 42 |
| Classification | RBF-SVC | C = 1, 10; gamma = scale, 0.01; class_weight = None, balanced |
| Classification | Logistic regression | C = 0.1, 1, 10; class_weight = None, balanced; max_iter = 3,000 |

This is **11 regression configurations and 14 classification configurations**, followed by classifier threshold tuning. It is a bounded, documented search rather than a claim that every possible algorithm has been exhausted. Random Forest remains part of the original benchmark; it is not a tuned candidate in this additional search.

For SVMs, **C** controls the penalty for fitting errors relative to regularization, **gamma** controls how locally the RBF similarity behaves, and SVR's **epsilon** defines a band of small residuals with no epsilon-insensitive loss. Ridge's **alpha** controls its coefficient penalty. More complex settings do not automatically generalize better, which is why we select them through validation.

The final training-selected regressor is **HistGradientBoostingRegressor**, with `max_leaf_nodes=15` and `l2_regularization=1.0`. The classifier is **RBF-SVC**, with `C=1`, `gamma="scale"` and `class_weight="balanced"`, wrapped in a cross-validated threshold tuner.

## 10. Nested validation and threshold selection

### Why cross-validation?

With 2,000 training respondents, a single validation split leaves one fixed subset for model comparison and can be sensitive to which people land there. Five-fold cross-validation rotates the validation role and uses the available training data more efficiently. A separate validation split is also valid; five folds are a practical project choice, not a universal optimum.

### Separating selection from evaluation

Choosing the best settings and reporting the same selection score can be optimistic. The integrated study therefore uses **five outer folds** to evaluate a selection procedure that operates inside each outer fitting sample:

1. Split the 2,000 training respondents into five outer folds.
2. Fit and select using 1,600 respondents; reserve 400 for that outer evaluation.
3. Within those 1,600 rows, use three inner folds to search model settings. Each inner fitting subset contains about 1,066–1,067 rows, and its validation subset about 533–534.
4. For classification, tune a decision-score threshold with cross-validation within those same 1,600 rows.
5. Predict the 400 outer validation respondents, who did not enter that fold's parameter or threshold selection.
6. Repeat for all five outer folds and report mean scores and fold standard deviations.
7. Repeat selection on all 2,000 training respondents, refit the final pipeline, then evaluate the reused 500-person test set.

Regression uses shuffled `KFold`; classification uses shuffled `StratifiedKFold`. Both use seed 42. The outer classifier folds preserve the approximate high/lower balance. No additional 500-person validation set is removed from the 2,000 training rows.

The same inner partition scheme is used for parameter selection and then threshold tuning. Its best scores are selection diagnostics, not independent performance estimates. **The outer scores evaluate the entire two-stage procedure**, whose selected estimator can differ from fold to fold.

### Class weighting and the decision threshold

Balanced class weights give errors in a less frequent class more influence during fitting. Scikit-learn sets a class's weight in proportion to the inverse of its frequency in the fitting sample. This changes the fitted penalty; it does not create synthetic respondents or change Q11 labels.

After parameter selection, `TunedThresholdClassifierCV` examines **51 cutoffs** on continuous decision scores and chooses one using inner-CV macro-F1. The final selected cutoff is approximately **−0.04168**. Scores on the high side of that operating boundary produce the high label; the other side produces the lower label. SVC decision scores are not calibrated probabilities, so this value is not a −4.2% probability.

The **label cutoff stays Q11 ≥ 8**. The tuned **prediction cutoff** acts on the model's decision score. These are different thresholds.

All outer scores remain internal validation of this specified workflow: the broader research design was developed using these training respondents. Independent confirmation requires new respondents or another survey wave.

## 11. Evaluation metrics in plain English

### Regression

| Metric | Meaning | Interpretation |
| --- | --- | --- |
| MAE | Mean absolute distance between predicted and actual Q11 | In Q11 points; lower is better |
| RMSE | Square root of the mean squared prediction error | In Q11 points; larger errors receive more weight; lower is better |
| R² | 1 − squared prediction error / squared error around the evaluation sample's mean | One means perfect predictions, zero matches that mean comparator, and negative values are possible |

We select regression settings by **lowest inner-CV RMSE**. Scikit-learn's search reports its negative because its search API maximizes a score; a negative selection score is not a negative RMSE.

### Classification

| Metric | Question it answers |
| --- | --- |
| Accuracy | Of all respondents, how many labels were correct? |
| Lower recall | Of actual lower-satisfaction respondents, how many did we detect? |
| Lower precision | Of everyone predicted lower, how many actually belonged to that group? |
| F1 for one class | How well are precision and recall balanced? `2 × precision × recall / (precision + recall)` |
| Macro-F1 | What is the unweighted mean of the lower-class F1 and high-class F1? |
| Balanced accuracy | What is the average recall of the two classes? |
| ROC-AUC | How well do continuous scores rank high above lower cases across possible cutoffs? |
| Confusion matrix | How many respondents fell into each actual/predicted combination? |

We select classifier settings and its score threshold by **macro-F1**, giving the two classes equal weight. Accuracy alone favors the more common group. Recall alone can be maximized by predicting everyone as lower; precision alone can favor detecting very few people. Macro-F1 reflects both kinds of error, while class-specific recall and precision keep the tradeoff visible.

For F1, larger values toward one are better, but there is no universal good/bad cutoff. Baselines, class balance and the consequences of errors determine usefulness. ROC-AUC is also between zero and one: 0.5 represents no ranking discrimination, one represents perfect ranking, and values below 0.5 are possible.

Class one is high satisfaction in the code. When reporting **lower** precision and recall, we explicitly treat class zero as the group of interest. Otherwise, a generic binary recall function would describe the high group.

## 12. Results: what each theme contributes

To investigate the value of the inputs, we hold the algorithm fixed and change the feature family. Comparisons use the same five training folds and include the same five shared controls. Regression uses fixed RBF-SVR; classification uses fixed balanced logistic regression.

| Inputs | Original input count | Mean CV RMSE ↓ | Mean CV macro-F1 ↑ |
| --- | ---: | ---: | ---: |
| Shared controls only | 5 | 1.106 | 0.559 |
| Controls + language/integration | 14 | 1.002 | 0.633 |
| Controls + economic/living | 14 | 1.035 | 0.608 |
| Controls + health/discrimination | 23 | 1.009 | 0.614 |
| Integrated: all themes and controls | 41 | **0.950** | **0.655** |

![Feature-family results on the same training folds](../report/oss_demo/feature_families.png)

Error bars show fold standard deviations. They are descriptive variability, not confidence intervals or a statistical-significance test.

**Interpretation:** each thematic family provides predictive information beyond the controls-only comparator under these configurations. Language/integration is the strongest individual theme in this comparison. Combining themes gives the lowest regression error and highest classification macro-F1 among these input sets, suggesting that the other domains contain complementary predictive information.

These comparisons change the number and content of inputs together. They do not prove that every added variable is useful, that one theme causes satisfaction or that language is universally more important than health. They also do not isolate the incremental value of removing one theme from an otherwise complete integrated model.

The integrated macro-F1 here, **0.655**, belongs to the **fixed balanced logistic model**. It differs from the **0.690** below because nested selection chooses model settings and a threshold. These experiments answer different questions and should not be mixed into one model-ranking table.

## 13. Results: integrated regression

| Metric | Outer validation: mean ± fold SD | Final model on reused test |
| --- | ---: | ---: |
| RMSE | **0.952 ± 0.034** | **0.993** |
| MAE | 0.713 ± 0.027 | **0.705** |
| R² | 0.287 ± 0.025 | **0.240** |

Source: [executed aggregate record](../report/oss_benchmark.json), `tasks.regression.nested_cv` and `tasks.regression.test`.

The final training-selected histogram gradient boosting model is about **0.705 Q11 points away on average** in absolute error on the reused test. RMSE is higher because it penalizes larger mistakes more. Test R² of 0.240 means approximately 24% lower squared error than predicting the test sample's own mean; it is not 24% classification accuracy or a causal explanation of 24% of well-being.

The model captures some systematic differences, but about 76% of the test squared variation relative to that mean remains in residual error. Unmeasured circumstances, measurement error and model limitations can all contribute; the study cannot quantify each source separately.

**Model selection did not establish a regression improvement over the fixed integrated SVR:** its outer RMSE was 0.950, compared with 0.952 for the selected procedure. The tiny test difference, 0.996 versus 0.993, is insufficient to claim meaningful improvement. We report the selected final configuration and this stability limit together.

## 14. Results: integrated classification

The final classifier is the training-selected balanced RBF-SVC with a cross-validated decision cutoff.

| Metric | Outer validation: mean ± fold SD | Final model on reused test |
| --- | ---: | ---: |
| Macro-F1 | **0.690 ± 0.011** | **0.696** |
| Lower recall | **67.2% ± 6.0 percentage points** | **68.6%** |
| Lower precision | 56.8% ± 2.4 percentage points | **57.0%** |
| High recall | 72.8% ± 4.4 percentage points | 72.9% |
| Balanced accuracy | 70.0% ± 1.4 percentage points | 70.7% |
| Accuracy | 70.9% ± 1.4 percentage points | **71.4%** |
| ROC-AUC | 0.767 ± 0.016 | **0.753** |

Source: [executed aggregate record](../report/oss_benchmark.json), `tasks.classification.nested_cv` and `tasks.classification.test`.

### The confusion matrix

| Actual group / predicted group | Predicted lower | Predicted high | Actual total |
| --- | ---: | ---: | ---: |
| Lower: Q11 < 8 | **118 correctly detected** | **54 missed** | 172 |
| High: Q11 ≥ 8 | **89 false lower predictions** | **239 correctly detected** | 328 |
| Predicted total | 207 | 293 | 500 |

![Current classifier test results and confusion matrix](../report/oss_demo/final_classification.png)

The counts explain the percentages:

- **Lower recall = 118 / 172 = 68.6%.** We recognize about seven in ten lower responses and miss about three in ten.
- **Lower precision = 118 / 207 = 57.0%.** Among people predicted lower, about 57% actually answered below eight. The other 89 predictions are false alerts.
- **High recall = 239 / 328 = 72.9%.** The model also misses some high responses by predicting them as lower.
- **Accuracy = (118 + 239) / 500 = 71.4%.** A constant high prediction would obtain 65.6% accuracy and detect no lower responses.

For the lower class, F1 is approximately **0.623**; for the high class, approximately **0.770**. Their simple mean is **0.696 macro-F1**. This is why macro-F1 differs from overall accuracy and from lower recall alone.

### What the errors mean for our objective

The model can identify a substantial share of lower-satisfaction answers, but its predictions are too uncertain to treat as individual ground truth. A survey response may also change with circumstances or time. The classifier is an educational prediction study, not a validated decision system for allocating assistance.

The original fixed integrated SVC detected only 78 of 172 lower cases. The current pipeline detects 118, but its false lower predictions also rise from 38 to 89. Its test ROC-AUC is almost unchanged, about 0.751 versus 0.753. This supports a better balance at the chosen operating point, rather than a large increase in underlying ranking ability. The comparison is preserved in the [diagnostic report](../report/oss_demo/comparison.html).

## 15. Current-model variables and errors

<!-- CURRENT-MODEL-AUDIT:START -->

### Current-configuration permutation importance

We froze the saved final model settings and the SVC decision cutoff. For interpretation only, we refit each estimator on **1,600 original training respondents** and shuffled each of the **41 original inputs 20 times** on the same **400 training-validation respondents**. All columns derived from an original input are transformed together by the pipeline.

**This is conditional exploratory interpretation.** The 400 rows are excluded from fitting these interpretation estimators, but they had already contributed to the earlier selection of settings and cutoff using all 2,000 training rows. These scores are not independent generalization estimates. The interpreted models are refits of the current configurations, rather than the identical fitted objects used for the final 500-person predictions. No test respondent enters permutation importance, and no variables were selected or dropped from these rankings.

For regression, positive importance is an **increase in RMSE** after shuffling. For classification, it is a **decrease in macro-F1**, with the saved cutoff held fixed. Shuffle SD describes variability between permutations, not a confidence interval or statistical significance. Correlated predictors can share information and reduce each other's measured importance.

We shuffle the original column before preprocessing, including its missing entries. The score therefore combines reliance on the answer and its missingness pattern; it does not isolate the effect of a numeric rating. For example, childcare non-applicability can carry information without proving that childcare itself causes satisfaction. The English labels below were checked against the workbook codebook.

**Regression: largest mean increases in RMSE**

| Feature | Mean importance | Shuffle SD |
| --- | ---: | ---: |
| Self-rated health (Q15) (`Q15`) | 0.0512 | 0.0135 |
| Korean proficiency composite (`korean_proficiency_10`) | 0.0306 | 0.0102 |
| Belonging to Seoul (Q20_2) (`Q20_2`) | 0.0268 | 0.0093 |
| Childcare/education difficulty (Q6_2) (`Q6_2`) | 0.0199 | 0.0052 |
| Neighborhood belonging (Q20_3) (`Q20_3`) | 0.0196 | 0.0051 |

**Classification: largest mean decreases in macro-F1**

| Feature | Mean importance | Shuffle SD |
| --- | ---: | ---: |
| Self-rated health (Q15) (`Q15`) | 0.0183 | 0.0116 |
| Belonging to Seoul (Q20_2) (`Q20_2`) | 0.0151 | 0.0112 |
| Discrimination at public institutions (Q24_3) (`Q24_3`) | 0.0123 | 0.0050 |
| Neighborhood belonging (Q20_3) (`Q20_3`) | 0.0110 | 0.0082 |
| Access to economic opportunities (Q6_6) (`Q6_6`) | 0.0105 | 0.0101 |

![Permutation importance of the current configurations](../report/oss_demo/current_importance.png)

### Why are regression and classification different in the conclusion?

> Regression predicts the full satisfaction score, while classification separates scores below eight from scores of eight or higher. A variable can help with exact scores without helping as much at that boundary. We also use different models and metrics, so their importance rankings can differ without contradicting each other. Neither ranking proves causation.

The rankings can differ because the models answer different questions. Regression predicts the full Q11 score from zero to ten, while classification predicts whether Q11 is at least eight. A feature can help predict differences within one group without helping to separate the groups at that cutoff. We also use different estimators and importance metrics: histogram gradient boosting with an increase in RMSE, and a thresholded RBF-SVC with a decrease in macro-F1. In the current training-subset audit, Self-rated health (Q15) actually ranks first in both tasks: shuffling it increases RMSE by 0.051 and decreases macro-F1 by 0.018, on average. Rankings below it differ. These rankings describe reliance of the refitted current configurations, not causal effects or contradictory conclusions. Their magnitudes cannot be compared directly across the two metrics.

The health-versus-Seoul-belonging example in the original ML slide described the earlier fixed benchmark. It should not be reused as the current ranking. Here health has the highest mean importance in both tasks, while Seoul belonging ranks second in classification. The small classification gap between health and belonging, relative to shuffle variability, does not establish a definitive ordering. Rankings may differ; they do not have to have different first-place variables.

For a simple example, distinguishing scores eight and nine can help regression without changing the high class. Distinguishing seven and eight affects the class boundary. The Q11 label cutoff of eight and the classifier's decision-score cutoff are separate concepts. A high importance does not show whether higher feature values increase or decrease satisfaction; it shows the loss of predictive performance when information is disrupted.

An example from our actual aggregate results: among the 21 test respondents who answered ten, the regressor's mean prediction was 8.344 and its MAE was 1.656 points. The separately trained classifier still correctly recognized 19 of them as high satisfaction (90.5%). Predicting the exact score and identifying the group can therefore lead to different assessments of the same respondents. Our classifier does not obtain its predictions by thresholding the regression predictions.

### Where the current models make mistakes

We refit the frozen final configurations on all **2,000 training respondents** and verified that their test metrics reproduce the saved experiment to an absolute tolerance of **1e-8**, including the exact **118 / 54 / 89 / 239** confusion counts. We then summarized predictions using predeclared Q11 bands. No new search was performed. Group metrics are suppressed when n < 10; no individual predictions or identifiers are published.

**Classification errors by actual score**

| Actual Q11 | n | Actual group | Correct / wrong group | Correct-group rate |
| --- | ---: | --- | ---: | ---: |
| 0-6 | 58 | Lower | 43 / 15 | 74.1% |
| 7 | 114 | Lower | 75 / 39 | 65.8% |
| 8 | 217 | High | 145 / 72 | 66.8% |
| 9 | 90 | High | 75 / 15 | 83.3% |
| 10 | 21 | High | 19 / 2 | 90.5% |

For Q11 below eight, the correct-group rate is lower recall within that band. For scores eight and above, it is high recall within the band. It is not precision, which would group respondents by their predicted label.

**Regression error and direction by actual score**

| Actual Q11 | n | MAE | RMSE | Mean prediction error |
| --- | ---: | ---: | ---: | ---: |
| 0-6 | 58 | 1.515 | 1.911 | +1.495 |
| 7 | 114 | 0.591 | 0.702 | +0.459 |
| 8 | 217 | 0.380 | 0.520 | -0.186 |
| 9 | 90 | 0.887 | 1.056 | -0.821 |
| 10 | 21 | 1.656 | 1.767 | -1.656 |

Of the 54 missed lower responses, 39 have Q11=7, immediately below the label cutoff. Of the 89 false lower alerts, 72 have Q11=8, immediately above the cutoff. The largest group-level regression MAE is 1.656 points for Q11=10 (n=21). Counts depend on group size, so compare the rates as well. Positive mean prediction error means overestimation; negative means underestimation. These are descriptive results on a reused test set and did not trigger any model or cutoff changes.

**What the errors mean:** Scores seven/eight have a 33.5% classification mistake rate (111/331), compared with 18.9% (32/169) at other scores. The boundary difficulty remains after accounting for group size: adjacent answers fall into different classes. Regression shows a different weakness: predictions are compressed toward the common middle/high scores. The 0–6 and ten bands account for 15.8% of respondents but 56.3% of total squared error. The overall MAE therefore hides much poorer prediction at the extremes. These patterns describe where the models fail; they do not establish the causes of those failures or justify changing the cutoff using test results.

![Current-model errors by actual satisfaction score](../report/oss_demo/current_errors.png)

The [results interpretation](../report/RESULTS_INTERPRETATION.md) connects these errors to both research questions, the controlled theme comparisons and the limits of practical use.

The numerical execution record is [current_model_audit.json](../report/current_model_audit.json). The [complete interpretation report](../report/CURRENT_MODEL_INTERPRETATION.md) includes all 41 feature rankings and the audit protocol. The [local HTML version](../report/oss_demo/current_model_audit.html) runs from aggregate evidence without respondent data.

<!-- CURRENT-MODEL-AUDIT:END -->

## 16. Answering our research questions

The [results interpretation](../report/RESULTS_INTERPRETATION.md) explains each finding, its practical meaning and its limits. In the fixed-SVR input-family study, integration reduces mean fold RMSE by 14.1% relative to controls and 5.2% relative to language/integration. These are controlled predictive comparisons, not causal effects or gains from the final tuning.

**Which measured circumstances provide useful information?** In the matched-fold comparisons, each theme predicts better than the common-controls-only model. Language and integration is the strongest individual family under the specified algorithms, while combining social, material and health-related information performs best among those input sets. This suggests that satisfaction is connected to several measured aspects of settling in; the evidence does not isolate causes or establish a universal ranking of life domains.

At the individual-input level, self-rated health has the largest mean importance in both current-configuration refits. Korean proficiency is second in regression, and Seoul belonging is second in classification. These are conditional rankings with shuffle variability, not immutable weights or causal priorities. A domain-level comparison and an individual-feature permutation audit answer different questions.

**How accurately can we predict satisfaction?** The final regressor obtains test MAE of 0.705 points and R² of 0.240. The classifier obtains test macro-F1 of 0.696 and lower recall of 68.6%, while producing 89 false lower predictions and missing 54 lower responses. The models capture useful patterns but leave substantial individual uncertainty. These test findings remain exploratory because the sample was previously inspected.

The error audit explains this uncertainty more precisely: 111 of the 143 classification mistakes occur at Q11=7 or Q11=8, and their mistake rate is 33.5%, compared with 18.9% at other scores. This remains a boundary difficulty after accounting for group size. Regression overestimates the 0–6 band by 1.495 points on average and underestimates scores of ten by 1.656 points. This is consistent with predictions being drawn toward the common middle/high scores. The 0–6 and ten groups comprise 15.8% of respondents but 56.3% of squared error; 74.2% of all predictions are within one Q11 point. Thus, aggregate accuracy hides uneven performance. The classifier can correctly identify a high group even when the regressor cannot recover its exact score.

Returning to our opening question, the most defensible conclusion is that **multiple aspects of settling in provide complementary predictive information**. This survey and these models do not show that a single factor determines satisfaction. A complete research result includes both the patterns we can predict and the people our models still misclassify.

## 17. Limitations and next steps

| Limitation | Why it matters | Next step |
| --- | --- | --- |
| One cross-sectional, self-reported wave | We observe co-occurring answers, not changes over time or causal effects. | Validate on another wave; use an appropriate causal design for intervention questions. |
| Previously inspected test set | It cannot provide fresh independent confirmation. | Reserve new respondents for final external evaluation. |
| Moderate sample and remaining errors | Rare scores and small subgroups may have unstable performance. | Study learning curves and repeated validation; report uncertainty. |
| Conditional missingness and imputation | A missing answer may reflect eligibility, response behavior or another mechanism. | Compare justified missingness/encoding strategies within training validation. |
| Operational group cutoff | Seven and eight differ by one point but fall into different classes. | Study alternative definitions using a predeclared sensitivity protocol. |
| Unweighted evaluation | Sample metrics do not establish population prevalence or population-representative effects. | Investigate appropriate survey-weight-aware evaluation. |
| Correlated inputs and limited attribution | Current-configuration permutation importance describes conditional reliance, not unique causal effects. | Repeat interpretation across samples and examine correlated inputs together. |
| No subgroup fairness audit | Overall scores can hide errors for particular groups. | Evaluate subgroup errors with adequate sample sizes and privacy safeguards. |

We used class weighting and threshold tuning to address the smaller group's errors, and a controls-only comparison to investigate added value. Independent validation is still outstanding. We make no statistical-significance claim from small score gaps or fold standard deviations.

## 18. Run the software and reproduce the study

### A. View the included results without respondent data

Clone the repository and open the [current-model variables and errors report](../report/oss_demo/current_model_audit.html) locally in a browser. The [diagnostic model-comparison report](../report/oss_demo/comparison.html) is also included. GitHub's file viewer displays HTML source rather than running these pages. Keep each report and its images together.

```bash
git clone https://github.com/Laura77-code/seoul-foreigners-ml.git
cd seoul-foreigners-ml
```

The figures and aggregate JSON are included. Viewing them requires no private workbook, server or model training.

### B. Set up Python and regenerate the reports

The current complete demonstration is built with `seoul-survey-build`; the older report commands remain component-level entry points. See [reproduction instructions](REPRODUCING.md) for the shortest current route.

Use **Python 3.12**. The numerical stack matches the saved fitting experiment: NumPy 1.26.4, pandas 2.2.3, SciPy 1.17.1 and scikit-learn 1.8.0. [requirements-lock.txt](../requirements-lock.txt) pins all runtime/test dependencies resolved in the clean release environment; [requirements-reproducible.txt](../requirements-reproducible.txt) identifies the numerical/modeling versions separately. Platform-specific wheels and Python patch versions can still differ. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it using the command for your system:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install and run from the repository root:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install --no-deps .
python -m pip check
seoul-survey-build
python -m pytest -q
python scripts/verify_release.py
```

If PowerShell restricts activation, call `.venv\Scripts\python.exe` and the executables under `.venv\Scripts` directly. The report command can also be invoked as `python -m seoul_foreigners_ml.oss_report`.

These commands rebuild HTML and figures from saved **aggregate results**. They do not fit a model or require respondent records. CI uses the pinned stack on Windows and Linux, runs public tests, checks notebook structure/syntax and regenerates all reports. A clean local Windows environment also refitted the frozen models and verified their saved test metrics; see [release validation](../report/RELEASE_VALIDATION.md).

### C. Reproduce preparation and model fitting with local data

1. Obtain the correct 2025 foreign-resident workbook and codebook from the [Seoul Survey source](https://data.seoul.go.kr/dataList/OA-15564/F/1/datasetView.do), subject to the provider's terms.
2. Place the local workbook at `data/raw/seoul_survey_foreigners_2025.xlsx`.
3. For notebook execution, install `python -m pip install -r requirements-notebooks.txt`, then run notebooks **00 and 01 in order**. Notebook 01 writes the modeling master and fixed training/test ID files into `data/processed/`.
4. Run notebooks **02–04**, then **05**, to reproduce the original thematic and integrated fixed benchmark.
5. Run the current integrated selection and family-comparison study:

```bash
seoul-survey-benchmark --data-root . --outer-folds 5 --inner-folds 3
seoul-survey-audit --data-root . --repeats 20
seoul-survey-build
```

`python -m seoul_foreigners_ml.oss_benchmark` is an alternative to the benchmark command. `--data-root` can point to another local project directory with the expected `data/processed/` files. Defaults write the aggregate record to `report/oss_benchmark.json`; `--output` can preserve another run separately.

The saved experiment and clean local audit used Python **3.12.6**, scikit-learn **1.8.0** and NumPy **1.26.4**. The previous NumPy 2.x requirement has been corrected. The audit freezes the saved model settings and decision cutoff, verifies the reproduced test metrics to 1e-8 absolute tolerance and exports only aggregate importance/error summaries. Seeds, ID order and feature definitions still matter. Numerical execution metadata is in [current_model_audit.json](../report/current_model_audit.json).

If you already have the processed files and only need to reproduce interpretation and errors, run `seoul-survey-audit --data-root . --repeats 20` followed by `seoul-survey-audit-report`; another nested search is unnecessary. `python -m seoul_foreigners_ml.current_audit` and `python -m seoul_foreigners_ml.audit_report` are equivalent module commands. The audit's settings/cutoff remain frozen even when descriptive errors or rankings look unfavorable.

The full fitting study performs nested searches and can take substantially longer than regenerating the report. Public CI does not download private data or rerun that study. The benchmark writes its final JSON atomically after all evaluations complete and exports no respondent rows, individual predictions or fitted model files.

## 19. Repository structure and quality checks

| Location | Purpose |
| --- | --- |
| `notebooks/00_data_understanding.ipynb` | Dataset audit and initial exploratory analysis |
| `notebooks/01_preprocessing.ipynb` | Codebook recoding, feature construction and common split |
| `notebooks/02_language_integration.ipynb` | Language and integration investigation |
| `notebooks/03_economic_living.ipynb` | Economic and living investigation |
| `notebooks/04_health_discrimination.ipynb` | Health, difficulties and discrimination investigation |
| `notebooks/05_global_ml_model.ipynb` | Original 41-input integrated benchmark and interpretation |
| [feature_sets.py](../src/seoul_foreigners_ml/feature_sets.py) | Executable input inventory and control/thematic families |
| [team_experiments.py](../src/seoul_foreigners_ml/team_experiments.py) | Shared preprocessing, fixed models, metrics and permutation audit |
| [oss_benchmark.py](../src/seoul_foreigners_ml/oss_benchmark.py) | Nested selection, class weights, threshold tuning and matched-fold family study |
| [current_audit.py](../src/seoul_foreigners_ml/current_audit.py) | Frozen-configuration reproduction, training-subset importance and aggregate test errors |
| [audit_report.py](../src/seoul_foreigners_ml/audit_report.py) | Current-variable/error interpretation, task comparison, figures and local HTML |
| [oss_report.py](../src/seoul_foreigners_ml/oss_report.py) | Local diagnostic HTML and figures from aggregate evidence |
| [build_readme_figures.py](../scripts/build_readme_figures.py) | Standalone current-result and feature-family figures |
| [oss_benchmark.json](../report/oss_benchmark.json) | Scores, fold choices, final settings, seed and execution versions |
| [current_model_audit.json](../report/current_model_audit.json) | Current importance rankings, error bands and numerical reproduction checks |
| [requirements-lock.txt](../requirements-lock.txt) | Pinned clean-environment runtime/test dependency snapshot |
| `docs/archive/thematic_findings/` | Historical thematic snapshots; current methods are in this guide |
| `docs/methodology/` | Fixed-benchmark contract and codebook history |
| `tests/` | Feature, metric, split, preprocessing and project checks |
| [ci.yml](../.github/workflows/ci.yml) | Public installation, automated verification and regeneration of report/README figures |

Tests check, among other things, exclusion of targets from inputs, feature-family consistency, lower-class metric orientation and that validation transformations do not change the fitting median. A raw-dataset test is skipped when the private workbook is absent. A passing public suite does not imply that all notebooks were re-executed with private data in CI.

Private raw data, processed respondent rows, split IDs and individual predictions are excluded from commits. Public notebooks retain source cells with execution outputs cleared to avoid publishing respondent previews. Code licensing does not grant rights to redistribute the source survey.

The [historical archive](archive/README.md) preserves the earlier Machine Learning course benchmark and course-specific drafts. The project overview, this guide and `report/oss_benchmark.json` describe the current OSS study. Earlier course-specific submission instructions do not apply to this OSS submission.

## 20. Development history and team contributions

The repository records development in stages, from the initial data study to the current validation toolkit. The dates and commits below are observable Git history, not reconstructed claims about hours worked.

| Recorded date | Development stage | Evidence |
| --- | --- | --- |
| October 5, 2026 | Project structure and initial data understanding | `9acc676`, [2f0c360](https://github.com/Laura77-code/seoul-foreigners-ml/commit/2f0c360) |
| October 25, 2026 | OSS infrastructure, shared methodology and preprocessing | `0bbac8f`, `87d9048`, [9ff8363](https://github.com/Laura77-code/seoul-foreigners-ml/commit/9ff8363) |
| November 2, 2026 | Language analysis and reusable shared experiments | [9fcd532](https://github.com/Laura77-code/seoul-foreigners-ml/commit/9fcd532), `b6bf775`, `8b716b2` |
| November 3, 2026 | Economic/living analysis and integration of team work | [d5e61c3](https://github.com/Laura77-code/seoul-foreigners-ml/commit/d5e61c3), `2c8e6d8` |
| November 22, 2026 | Consolidated corrected benchmark and reproducibility work | [98c214a](https://github.com/Laura77-code/seoul-foreigners-ml/commit/98c214a), `24dcc1a`, `1ec2e1e` |
| December 4, 2026 | Nested selection, threshold tuning, aggregate demo and OSS documentation | [f920eb8](https://github.com/Laura77-code/seoul-foreigners-ml/commit/f920eb8), `9707f91`, `55540c6` |

| Team member | Recorded contributions | Example commits |
| --- | --- | --- |
| Laura / Mopa | Data understanding, preprocessing, shared experiments and integration | `9ff8363`, `8b716b2`, `98c214a` |
| Tien / 24102628DuongThuyTien | Language and integration analysis | `9fcd532`, `b6bf775` |
| Akari / akare02 | Economic and living analysis | `d5e61c3` |

Use `git log --all --date=short --format="%h %ad %an %s"` and inspect individual diffs to verify the record. These examples describe committed work; they do not assign unverified authorship of every analysis. Each member should review the study and make any additional contributions under their own identity.

**Assistance disclosure:** OpenAI Codex assisted with the OSS selection experiment, frozen-model audit, report generators, tests, result figures and documentation. The team is responsible for reviewing, reproducing and explaining the work. We use library implementations of algorithms and do not claim to have implemented SVMs, tree ensembles or cross-validation from scratch.

For the OSS submission, the supplied notice requires a public repository URL and a matching source ZIP by **December 6, 2026, 23:59 Korea time**, submitted through e-Class. The public README, runnable demonstration, references, license and actual team Git history form the submission documentation; separate slides are not required by that notice.

## 21. References, attribution and license

### Data and conceptual background

- [Seoul Metropolitan Government: Seoul Survey](https://data.seoul.go.kr/dataList/OA-15564/F/1/datasetView.do). Source of 2025 foreign-resident data and questionnaire/codebook. Survey material remains subject to the provider's terms.
- [OECD Guidelines on Measuring Subjective Well-being (2013)](https://doi.org/10.1787/9789264191655-en). Background on measurement; it does not validate this project's binary cutoff or predictive results.
- [Diener et al., The Satisfaction With Life Scale (1985)](https://doi.org/10.1207/s15327752jpa4901_13). Conceptual background. That multi-item instrument is distinct from the Seoul Survey's single Q11 item.

### Software and algorithm implementations

- [scikit-learn](https://scikit-learn.org/stable/), BSD-3-Clause: estimators, pipelines, encoders, imputers, scaling, CV, metrics, threshold tuning and permutation importance. See [Pedregosa et al. (2011)](https://jmlr.org/papers/v12/pedregosa11a.html).
- [pandas](https://pandas.pydata.org/), BSD-3-Clause: tabular preparation and analysis.
- [NumPy](https://numpy.org/), BSD-3-Clause: numerical operations and transformations.
- [SciPy](https://scipy.org/), BSD-3-Clause: numerical routines used by the modeling stack.
- [threadpoolctl](https://github.com/joblib/threadpoolctl), BSD-3-Clause: numerical thread limits in the reproducible audit.
- [Matplotlib](https://matplotlib.org/), Matplotlib license: result figures.
- [openpyxl](https://openpyxl.readthedocs.io/), MIT: Excel workbook reading.
- [Jupyter](https://jupyter.org/), BSD licenses for notebook components: executable research notebooks.
- [pytest](https://docs.pytest.org/), MIT: automated checks.

Our project-specific work connects codebook-aware preparation, consistent feature families, shared experimental functions, model evaluation, error interpretation, tests and reporting. The references identify external software and research foundations rather than presenting their implementations as our own.

The project code is released under the [MIT license](../LICENSE). The survey and third-party dependencies retain their own terms. Citation metadata is available in [CITATION.cff](../CITATION.cff).


## Visual presentation and reproducible reports

The [visual system](DESIGN.md) documents the presentation palette, self-hosted OFL fonts, scientific-figure sources and validated process diagram. Run `seoul-survey-build` to generate the complete offline demonstration from saved aggregate evidence. The numerical results and frozen settings are unchanged by the documentation/presentation refresh.
