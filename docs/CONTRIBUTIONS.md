# Team and development evidence

[Overview](../README.md) · [Technical decisions](PROJECT_DECISIONS.md)

The three team members are Laura, Tien and Akari. Git records Laura under Mopa and Laura Natalia Morales Parada, Tien under 24102628DuongThuyTien, and Akari under akare02. Multiple author identities are aliases, not additional teammates.

| Member | Verified committed work | Inspect the actual changes |
| --- | --- | --- |
| Laura / Mopa | Initial data audit, common preprocessing, shared experiment functions and integration | [9ff8363](https://github.com/Laura77-code/seoul-foreigners-ml/commit/9ff8363), [8b716b2](https://github.com/Laura77-code/seoul-foreigners-ml/commit/8b716b2), [98c214a](https://github.com/Laura77-code/seoul-foreigners-ml/commit/98c214a) |
| Tien | Language/integration analysis and notebook work | [9fcd532](https://github.com/Laura77-code/seoul-foreigners-ml/commit/9fcd532), [b6bf775](https://github.com/Laura77-code/seoul-foreigners-ml/commit/b6bf775) |
| Akari | Economic/living notebook and findings | [d5e61c3](https://github.com/Laura77-code/seoul-foreigners-ml/commit/d5e61c3) |

## Recorded development stages

| Date in Git history | Observable stage | Evidence |
| --- | --- | --- |
| October 5, 2026 | Project structure and initial data understanding | `9acc676`, `2f0c360` |
| October 25 | Shared methodology and preprocessing | `87d9048`, `9ff8363` |
| November 2–3 | Team thematic analyses and shared experiment code | `9fcd532`, `8b716b2`, `d5e61c3` |
| November 22 | Consolidated corrected benchmark and reproducibility work | `98c214a`, `1ec2e1e` |
| December 4 | Nested selection, class-sensitive evaluation and aggregate reports | `f920eb8`, `9707f91` |
| December 5 | Pinned environment, frozen-model reproduction, current importance and error audit | `3426f24`, `c08bc43` |

Dates and scopes are observable records, not claims about hours worked or equal workload. The current documentation/presentation refresh preserves these commits and does not rewrite authorship. Use `git log --all --date=short --format="%h %ad %an %s"` and inspect individual diffs.

## Assistance and responsibility

OpenAI Codex assisted with the OSS selection experiment, frozen-model audit, report builders, tests, visual assets and documentation. The team is responsible for checking, reproducing and explaining the submitted study. The estimator and preprocessing algorithms are external library implementations; [implementation boundaries](PROJECT_DECISIONS.md#our-code-and-external-implementations) identify our work and its dependencies.
