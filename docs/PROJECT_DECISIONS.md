# Decisions and implementation evidence

[Overview](../README.md) · [Study guide](STUDY_GUIDE.md) · [Team record](CONTRIBUTIONS.md)

Our contribution is a reproducible survey-analysis workflow around established ML implementations. The depth is visible in the following decisions and executable evidence.

| Decision or difficulty | Resolution and rationale | Evidence |
| --- | --- | --- |
| Numeric storage hides questionnaire semantics | Interpret category codes, ordered answers and real quantities using the codebook | [Preparation notebook](../notebooks/01_preprocessing.ipynb), [input inventory](../src/seoul_foreigners_ml/feature_sets.py) |
| Code 9 can mean non-applicability, not a high rating | Recode eligible Q6/Q24 values to missing; keep valid Q11=9 | [Codebook change log](methodology/change_log.md) |
| Questionnaire routing creates conditional absence | Preserve nominal missingness as a category and numeric absence with indicators | [Shared preprocessing](../src/seoul_foreigners_ml/team_experiments.py) |
| Different team partitions would confound comparisons | Save and validate common IDs, 2,000 train / 500 test, stratified by the binary target | [Split/load validation](../src/seoul_foreigners_ml/team_experiments.py) |
| Scale and target leakage can inflate results | Exclude targets/IDs/proximal satisfaction items; fit learned preprocessing inside folds | [Feature validation and pipelines](../src/seoul_foreigners_ml/team_experiments.py), [tests](../tests/test_experiment_contract.py) |
| A majority prediction can look accurate | Select with macro-F1 and expose both groups' recall/precision and confusion counts | [Metrics](../src/seoul_foreigners_ml/oss_benchmark.py), [current audit](../report/current_model_audit.json) |
| Searching and reporting one CV score can be optimistic | Use five outer folds to assess three-fold selection and classifier threshold tuning | [Nested study](../src/seoul_foreigners_ml/oss_benchmark.py) |
| Theme comparisons can mix input and algorithm effects | Hold the algorithm fixed and compare controls, themes and integration on matched folds | [Saved family study](../report/oss_benchmark.json) |
| Earlier test results were already viewed | State that the holdout is reused and exploratory; freeze models before error analysis | [Frozen audit](../src/seoul_foreigners_ml/current_audit.py) |
| Old feature rankings no longer describe current configurations | Refit current settings on training subsets and report conditional permutation reliance with shuffle SD | [Interpretation report](../report/CURRENT_MODEL_INTERPRETATION.md) |
| One aggregate score hides important failures | Audit actual Q11 bands, absolute error and prediction direction; suppress small-group details | [Error aggregation](../src/seoul_foreigners_ml/current_audit.py) |
| Environment drift changes reproducibility | Pin runtime/test dependencies and build backend; reproduce final metrics in a clean environment | [Dependency lock](../requirements-lock.txt), [release checks](../report/RELEASE_VALIDATION.md) |
| A reader should not need private records to understand the work | Generate offline reports from aggregate JSON, with packaged fonts and source-backed diagrams | [Report builder](../src/seoul_foreigners_ml/portfolio_report.py) |

## Our code and external implementations

We implement feature inventories, questionnaire-aware preparation, shared experiment orchestration, frozen-configuration reconstruction, error aggregation, report builders and project checks. The notebooks connect those components into the research process.

Scikit-learn implements the estimators, pipelines, imputers, encoders, scalers, CV/search, threshold wrappers, metrics and permutation algorithm. pandas, NumPy and SciPy provide data/numerical operations. Matplotlib renders the scientific figures. Archify generated the validated process SVG. Font files are distributed with their OFL licenses. These are credited in the project references; we do not claim to have implemented their algorithms from scratch.

Codex assistance with the OSS extension, reporting, checks and documentation is disclosed. The team remains responsible for reviewing and explaining the work. No additional teammate authors or contributions are invented for the final release.
