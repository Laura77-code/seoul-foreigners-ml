# Process diagram source

[Visual system](../DESIGN.md) · [Editable workflow candidate](study_workflow.json)

The candidate records the original split/selection workflow, with seven source references pinned to Git commit `c08bc43`. The numerical workflow has not changed in the documentation refresh. Archify validated the candidate and exported the packaged SVG at `src/seoul_foreigners_ml/assets/workflow.svg`.

The public demonstration only needs that SVG, not Archify or a browser automation dependency. For editing the diagram, use a full Git clone containing the pinned commit and a separately installed [Archify](https://github.com/tt-a1i/archify). Follow its workflow `finalize` command with `--repo-root .`, then export to a new SVG filename and visually review it before replacing the packaged asset. `meta.output` names the ignored local `.archify/` authoring path; it is not a public report link.

Source claims: the survey loader validates 2,500 rows and the 2,000/500 split; notebook 01 constructs the stratified split; the benchmark module performs nested selection, refitting, evaluation and aggregate export. Test rows were previously inspected, so the diagram labels test evaluation exploratory.
