# Current model variables and errors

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

![Permutation importance of the current configurations](oss_demo/current_importance.png)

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

![Current-model errors by actual satisfaction score](oss_demo/current_errors.png)

The [results interpretation](RESULTS_INTERPRETATION.md) connects these errors to both research questions, the controlled theme comparisons and the limits of practical use.

The numerical execution record is [current_model_audit.json](current_model_audit.json). The [complete interpretation report](CURRENT_MODEL_INTERPRETATION.md) includes all 41 feature rankings and the audit protocol. The [local HTML version](oss_demo/current_model_audit.html) runs from aggregate evidence without respondent data.

## All original-input importances

### Regression: increase in RMSE

| Feature | Mean importance | Shuffle SD |
| --- | ---: | ---: |
| Self-rated health (Q15) (`Q15`) | 0.0512 | 0.0135 |
| Korean proficiency composite (`korean_proficiency_10`) | 0.0306 | 0.0102 |
| Belonging to Seoul (Q20_2) (`Q20_2`) | 0.0268 | 0.0093 |
| Childcare/education difficulty (Q6_2) (`Q6_2`) | 0.0199 | 0.0052 |
| Neighborhood belonging (Q20_3) (`Q20_3`) | 0.0196 | 0.0051 |
| Housing deposit (log) (`SQ6_1_log1p`) | 0.0163 | 0.0043 |
| Education level (DQ4_1) (`DQ4_1`) | 0.0144 | 0.0047 |
| Discussing neighborhood matters (Q19_2) (`Q19_2`) | 0.0140 | 0.0056 |
| Visa/residence status (SQ2) (`SQ2`) | 0.0128 | 0.0042 |
| Social prejudice/discrimination difficulty (Q6_5) (`Q6_5`) | 0.0126 | 0.0032 |
| Housing type (SQ5) (`SQ5`) | 0.0112 | 0.0030 |
| Housing difficulty (Q6_11) (`Q6_11`) | 0.0106 | 0.0046 |
| Belonging to origin country (Q20_4) (`Q20_4`) | 0.0106 | 0.0054 |
| Residence duration (log) (`months_in_korea_log1p`) | 0.0103 | 0.0034 |
| Housing tenure (SQ6) (`SQ6`) | 0.0071 | 0.0021 |
| Knowing neighbors (Q19_1) (`Q19_1`) | 0.0069 | 0.0039 |
| Resolving administrative complaints (Q6_8) (`Q6_8`) | 0.0062 | 0.0026 |
| Nationality (SQ1) (`SQ1`) | 0.0062 | 0.0035 |
| Building relationships with Koreans (Q6_7) (`Q6_7`) | 0.0062 | 0.0041 |
| Mutual help among neighbors (Q19_3) (`Q19_3`) | 0.0060 | 0.0022 |
| Belonging to Korea (Q20_1) (`Q20_1`) | 0.0053 | 0.0018 |
| Discrimination in streets/neighborhood (Q24_1) (`Q24_1`) | 0.0043 | 0.0042 |
| Employment type (DQ2) (`DQ2`) | 0.0042 | 0.0034 |
| Age (`age`) | 0.0041 | 0.0036 |
| Access to economic opportunities (Q6_6) (`Q6_6`) | 0.0038 | 0.0020 |
| Income bracket (DQ3) (`DQ3`) | 0.0036 | 0.0019 |
| Visa/residence-status procedures (Q6_12) (`Q6_12`) | 0.0029 | 0.0017 |
| Workplace discrimination (Q24_5) (`Q24_5`) | 0.0027 | 0.0036 |
| Language difficulty (Q6_1) (`Q6_1`) | 0.0026 | 0.0025 |
| Discrimination in shops/restaurants/banks (Q24_2) (`Q24_2`) | 0.0025 | 0.0019 |
| Adapting to Korean daily culture (Q6_3) (`Q6_3`) | 0.0022 | 0.0023 |
| Local events/meetings (Q19_4) (`Q19_4`) | 0.0022 | 0.0021 |
| Food difficulty (Q6_4) (`Q6_4`) | 0.0021 | 0.0021 |
| Using healthcare services (Q6_10) (`Q6_10`) | 0.0013 | 0.0007 |
| Access to skills education (Q6_9) (`Q6_9`) | 0.0006 | 0.0016 |
| Education status (DQ4_2) (`DQ4_2`) | 0.0003 | 0.0004 |
| Occupation (DQ1) (`DQ1`) | 0.0003 | 0.0008 |
| Discrimination by landlords/agents (Q24_4) (`Q24_4`) | -0.0012 | 0.0027 |
| Monthly rent (log) (`SQ6_2_log1p`) | -0.0015 | 0.0042 |
| Sex as recorded (SQ7) (`SQ7`) | -0.0022 | 0.0014 |
| Discrimination at public institutions (Q24_3) (`Q24_3`) | -0.0025 | 0.0029 |

### Classification: decrease in macro-F1

| Feature | Mean importance | Shuffle SD |
| --- | ---: | ---: |
| Self-rated health (Q15) (`Q15`) | 0.0183 | 0.0116 |
| Belonging to Seoul (Q20_2) (`Q20_2`) | 0.0151 | 0.0112 |
| Discrimination at public institutions (Q24_3) (`Q24_3`) | 0.0123 | 0.0050 |
| Neighborhood belonging (Q20_3) (`Q20_3`) | 0.0110 | 0.0082 |
| Access to economic opportunities (Q6_6) (`Q6_6`) | 0.0105 | 0.0101 |
| Mutual help among neighbors (Q19_3) (`Q19_3`) | 0.0104 | 0.0022 |
| Korean proficiency composite (`korean_proficiency_10`) | 0.0084 | 0.0076 |
| Access to skills education (Q6_9) (`Q6_9`) | 0.0084 | 0.0039 |
| Childcare/education difficulty (Q6_2) (`Q6_2`) | 0.0079 | 0.0061 |
| Discrimination by landlords/agents (Q24_4) (`Q24_4`) | 0.0066 | 0.0054 |
| Housing deposit (log) (`SQ6_1_log1p`) | 0.0047 | 0.0078 |
| Belonging to origin country (Q20_4) (`Q20_4`) | 0.0045 | 0.0069 |
| Nationality (SQ1) (`SQ1`) | 0.0045 | 0.0035 |
| Discussing neighborhood matters (Q19_2) (`Q19_2`) | 0.0042 | 0.0060 |
| Sex as recorded (SQ7) (`SQ7`) | 0.0037 | 0.0027 |
| Housing type (SQ5) (`SQ5`) | 0.0036 | 0.0049 |
| Residence duration (log) (`months_in_korea_log1p`) | 0.0033 | 0.0053 |
| Building relationships with Koreans (Q6_7) (`Q6_7`) | 0.0029 | 0.0037 |
| Monthly rent (log) (`SQ6_2_log1p`) | 0.0025 | 0.0063 |
| Income bracket (DQ3) (`DQ3`) | 0.0020 | 0.0040 |
| Resolving administrative complaints (Q6_8) (`Q6_8`) | 0.0016 | 0.0059 |
| Discrimination in shops/restaurants/banks (Q24_2) (`Q24_2`) | 0.0016 | 0.0069 |
| Belonging to Korea (Q20_1) (`Q20_1`) | 0.0013 | 0.0042 |
| Housing tenure (SQ6) (`SQ6`) | 0.0011 | 0.0043 |
| Language difficulty (Q6_1) (`Q6_1`) | 0.0010 | 0.0066 |
| Social prejudice/discrimination difficulty (Q6_5) (`Q6_5`) | 0.0007 | 0.0074 |
| Age (`age`) | 0.0003 | 0.0078 |
| Visa/residence-status procedures (Q6_12) (`Q6_12`) | -0.0002 | 0.0049 |
| Education level (DQ4_1) (`DQ4_1`) | -0.0002 | 0.0066 |
| Occupation (DQ1) (`DQ1`) | -0.0004 | 0.0046 |
| Employment type (DQ2) (`DQ2`) | -0.0008 | 0.0032 |
| Education status (DQ4_2) (`DQ4_2`) | -0.0010 | 0.0020 |
| Visa/residence status (SQ2) (`SQ2`) | -0.0012 | 0.0062 |
| Adapting to Korean daily culture (Q6_3) (`Q6_3`) | -0.0019 | 0.0067 |
| Local events/meetings (Q19_4) (`Q19_4`) | -0.0019 | 0.0053 |
| Using healthcare services (Q6_10) (`Q6_10`) | -0.0028 | 0.0036 |
| Food difficulty (Q6_4) (`Q6_4`) | -0.0029 | 0.0049 |
| Knowing neighbors (Q19_1) (`Q19_1`) | -0.0033 | 0.0038 |
| Discrimination in streets/neighborhood (Q24_1) (`Q24_1`) | -0.0044 | 0.0038 |
| Housing difficulty (Q6_11) (`Q6_11`) | -0.0044 | 0.0041 |
| Workplace discrimination (Q24_5) (`Q24_5`) | -0.0076 | 0.0065 |

## Execution protocol

```json
{
  "utc": "2026-12-05T07:02:13.213702+00:00",
  "seed": 42,
  "benchmark_sha256": "48852052d9383930d8494e0bf7be2f45c15fd73ee53c77dca190a69b69b103a6",
  "training_rows": 2000,
  "importance_fitting_rows": 1600,
  "importance_validation_rows": 400,
  "test_rows": 500,
  "importance_repeats": 20,
  "minimum_reported_group_size": 10,
  "selection_status": "All model settings and classifier cutoff frozen from saved benchmark; no search",
  "importance_status": "Conditional exploratory training-sample interpretation: settings/cutoff were selected using all 2000 training respondents, including this interpretation subset",
  "test_status": "Previously inspected holdout; descriptive error analysis only; no test-driven model changes",
  "importance_metrics": {
    "regression": "increase in RMSE",
    "classification": "decrease in macro-F1"
  },
  "score_bands": [
    "0-6",
    "7",
    "8",
    "9",
    "10"
  ],
  "uncertainty": "Permutation SD describes shuffle variability, not population uncertainty or a confidence interval"
}
```
