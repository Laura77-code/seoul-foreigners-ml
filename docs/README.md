# Documentation map

[Project overview](../README.md) · [Offline demonstration](../report/oss_demo/index.html)

Start with the project README for the problem, software and current results. Choose a route below when you need more detail.

| Reader's question | Read next |
| --- | --- |
| What do the findings mean, and what remains uncertain? | [Results interpretation](../report/RESULTS_INTERPRETATION.md) |
| How did the study work from start to finish? | [Detailed study guide](STUDY_GUIDE.md) |
| How can I install, run or reproduce it? | [Reproduction instructions](REPRODUCING.md) |
| Why were the technical choices made? | [Decisions and implementation evidence](PROJECT_DECISIONS.md) |
| What variables and errors explain the current models? | [Current interpretation report](../report/CURRENT_MODEL_INTERPRETATION.md) |
| Who contributed, and what can be verified? | [Team contribution record](CONTRIBUTIONS.md) |
| Where does each part of the repository belong? | [Repository map](REPOSITORY_MAP.md) |
| How was the presentation system made? | [Visual system and asset provenance](DESIGN.md) |
| What did the earlier ML benchmark show? | [Historical archive](archive/README.md) |

## Current sources of truth

- **Exact inputs:** `src/seoul_foreigners_ml/feature_sets.py`.
- **Selection procedure and results:** `src/seoul_foreigners_ml/oss_benchmark.py` and `report/oss_benchmark.json`.
- **Frozen-configuration interpretation and errors:** `src/seoul_foreigners_ml/current_audit.py` and `report/current_model_audit.json`.
- **Installation:** the pinned `requirements-lock.txt`, package metadata and CI workflow.

Reports and figures are derived from those JSON records. They do not replace the underlying evidence. No new fitting or model selection is performed when building the public demonstration.
