# Repository map

[Overview](../README.md) · [Documentation map](README.md)

```text
README.md                    First read: problem, software, current evidence
docs/
  STUDY_GUIDE.md              Complete start-to-finish research explanation
  REPRODUCING.md             Installation, fitting and public demo commands
  PROJECT_DECISIONS.md        Technical choices and implementation evidence
  CONTRIBUTIONS.md            Verified team work and development record
  methodology/               Fixed-benchmark contract and codebook change log
  diagrams/                  Editable source of the process diagram
  archive/                   Superseded snapshots and ML course material
src/seoul_foreigners_ml/      Reusable Python package and command entry points
notebooks/                   Audit, preparation and original thematic study
report/
  oss_benchmark.json         Canonical selection / family-comparison evidence
  current_model_audit.json   Canonical importance / error / reproduction evidence
  CURRENT_MODEL_INTERPRETATION.md
  RESULTS_INTERPRETATION.md   Research answers, error meaning and practical limits
  RELEASE_VALIDATION.md
  oss_demo/                  Offline demonstration and derived visual assets
tests/                       Scientific-contract and documentation checks
scripts/                     Verification and compatibility entry points
data/raw/                    Local workbook instructions; no workbook shipped
data/processed/              Ignored local prepared data
results/, figures/           Ignored local notebook exports
```

## Follow the computation

| Component | Responsibility |
| --- | --- |
| Notebooks 00–01 | Audit survey semantics, construct features and save the common ID split |
| Notebooks 02–05 | Original fixed thematic and integrated benchmark |
| `feature_sets.py` | The 41 original inputs and their feature types/families |
| `team_experiments.py` | Shared preprocessing, fixed candidates and baseline evaluation |
| `oss_benchmark.py` | Nested parameter selection, threshold tuning and matched-fold family study |
| `current_audit.py` | Frozen-model reproduction and aggregate interpretation/error audit |
| `portfolio_report.py` | Build the complete current-results demonstration |
| `results_interpretation.py` | Connect aggregate findings to research questions and derive error/tradeoff contrasts |
| `audit_report.py`, `oss_report.py`, `overview_figures.py` | Detailed interpretation, secondary comparisons and scientific figures |
| `report_style.py`, `assets/` | Shared visual rules, local fonts and process SVG |

The root has one primary README. Historical instructions and drafts are isolated under `docs/archive/`, clearly labeled and linked only as provenance. The old Word draft duplicates historical report content and is retained in Git history rather than the current source ZIP. Reorganization preserves the original team commits and notebook source code.
