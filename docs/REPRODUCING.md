# Install and reproduce

[Overview](../README.md) · [Detailed study](STUDY_GUIDE.md) · [Documentation map](README.md)

## View the included demonstration

Open `report/oss_demo/index.html` in a local browser after downloading or cloning the repository. Its sibling pages explain what the results mean, current variables/errors and historical benchmark context. The [results interpretation](../report/RESULTS_INTERPRETATION.md) is also readable directly on GitHub. Keep the directory together: figures and self-hosted fonts are local assets. GitHub displays HTML source rather than executing it in its file viewer.

Viewing the saved report requires no Python, server, network or respondent data. The README also displays the main figures directly on GitHub.

## Install the pinned environment

Use **Python 3.12**; the clean numerical reproduction used 3.12.6. Run commands from the repository root.

```bash
git clone https://github.com/Laura77-code/seoul-foreigners-ml.git
cd seoul-foreigners-ml
python -m venv .venv
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
```

```bash
# macOS / Linux
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install --no-deps .
python -m pip check
seoul-survey-build
python -m pytest -q
python scripts/verify_release.py
python scripts/check_documentation.py
```

`seoul-survey-build` regenerates the complete offline demonstration from the two saved aggregate JSON files. To choose an output folder: `seoul-survey-build --output build/demo`. `python -m seoul_foreigners_ml.portfolio_report` is an equivalent entry point. If PowerShell restricts activation, invoke `.venv\Scripts\python.exe` and the executables in `.venv\Scripts` directly.

The numerical stack is pinned to NumPy 1.26.4, pandas 2.2.3, SciPy 1.17.1 and scikit-learn 1.8.0. The full runtime/test snapshot is [requirements-lock.txt](../requirements-lock.txt). Fonts are packaged under their OFL licenses, and require no web font service. OS wheels and Python patch versions can differ; exact numerical checks use the tolerance documented below.

## Reproduce model fitting with the survey

1. Obtain the 2025 foreign-resident workbook and its codebook from the [Seoul Survey source](https://data.seoul.go.kr/dataList/OA-15564/F/1/datasetView.do), subject to its terms.
2. Place it at `data/raw/seoul_survey_foreigners_2025.xlsx`.
3. Install the optional notebook tools: `python -m pip install -r requirements-notebooks.txt`.
4. Execute notebooks 00 and 01 in order. They audit the raw survey and create `data/processed/seoul_foreigners_modeling_master.csv`, `train_ids.csv` and `test_ids.csv`.
5. Run notebooks 02–05 to reproduce the original fixed thematic/integrated study, if needed.
6. Reproduce the current selection study and audit:

```bash
seoul-survey-benchmark --data-root . --outer-folds 5 --inner-folds 3
seoul-survey-audit --data-root . --repeats 20
seoul-survey-build
```

The benchmark performs nested searches and can take longer than the report build. If processed files already exist in another local project folder, supply that directory with `--data-root`. If only interpretation and errors need reproduction, the audit can use the saved benchmark directly; another search is unnecessary.

The audit freezes saved settings and the exact classifier cutoff, refits the final configurations and compares test metrics to the saved evidence. It accepts an absolute scalar difference of 1e-8 and requires identical confusion counts. This clean local check reproduced every scalar exactly. It then uses a training-only 1,600/400 refit for conditional permutation interpretation, with 20 shuffles per original input.

## What the checks cover

Public CI runs on Windows and Linux: installation, dependency consistency, scientific-contract tests, notebook structure/syntax, complete report generation and current-documentation links. It does not download respondent data or execute the private-data notebooks. A dataset-specific test is skipped without the local workbook.

The last numerical audit refitted final configurations, not the entire nested search. Test data were previously inspected; neither frozen-model errors nor importance are independent external validation. See [release validation](../report/RELEASE_VALIDATION.md).

## Generated files and data boundaries

`report/*.json` are canonical aggregate execution evidence. `report/oss_demo/` is the derived presentation. `results/`, `figures/` and `data/processed/` hold ignored local analysis outputs. Raw/processed respondent data, split IDs, row-level predictions and environment directories are excluded from the source ZIP. Do not publish notebook respondent previews after execution.
