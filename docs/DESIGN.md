# Visual system and asset provenance

The team's revised ML presentation provides the narrative and visual reference: a question grounded in studying abroad, a visible preparation/evaluation workflow, separate regression/classification objectives, and an honest conclusion about prediction limits.

## Shared visual rules

- Navy `#0F172A`: titles and primary text.
- Teal `#0F766E`: regression and the main research process.
- Orange `#EA580C` / darker `#C2410C`: classification and emphasis.
- Slate `#475569`, pale `#F8FAFC`: explanatory text and reading surfaces.
- Plus Jakarta Sans for body/data labels; Fraunces for report headings. These match the fonts specified in the PPT. Font files and their OFL licenses are packaged locally for offline viewing.

Pages use editorial sections, anchored navigation, readable paragraphs, accessible focus states and scrollable tables on narrow screens. Scientific plots retain titles, units, evaluation context and uncertainty descriptions. Decorative imagery and invented results are not used.

## Asset sources and reproduction

| Asset | Source |
| --- | --- |
| Current metrics, confusion counts and feature-family plots | `report/oss_benchmark.json` |
| Current importance and score-band errors | `report/current_model_audit.json` |
| Feature-to-target diagram | `portfolio_report.input_diagram`; explanatory geometry, no inferred statistics |
| Preparation/evaluation workflow | [Editable source](diagrams/study_workflow.json); Archify validated its seven code references at commit `c08bc43` and exported SVG |
| Shared HTML/plot styling | `src/seoul_foreigners_ml/report_style.py` |

Run `seoul-survey-build` to regenerate the data figures, HTML pages and feature-to-target SVG. The validated workflow SVG is a packaged static asset; its editable candidate and source links support review. [Archify](https://github.com/tt-a1i/archify), Apache-2.0, is an authoring tool; its browser runtime is not required to use this demonstration.

The [Archify export attribution and Apache-2.0 license](diagrams/ARCHIFY-LICENSE.txt) are included in the source and packaged assets.

Font sources: [Plus Jakarta Sans](https://github.com/google/fonts/tree/main/ofl/plusjakartasans) and [Fraunces](https://github.com/google/fonts/tree/main/ofl/fraunces), distributed under their included SIL Open Font License texts in `src/seoul_foreigners_ml/assets/fonts/`. Font licenses are distinct from the MIT project code license.
