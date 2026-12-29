# Animake agent working agreement

Read this file, the root README, and the relevant modeling skill before starting.
Treat this repository as the shared project workspace: keep useful work easy for
the next agent to find, run, and improve.

## One project, one repository

- Work from the existing Animake checkout on the assigned machine. Confirm the
  repository root, branch, status, and available disk before starting.
- Use the existing project workspace for parallel work. Assign each job its own
  branch and, when needed, a scoped Git worktree under the project's
  `.worktrees/` area; managed cloud jobs use independent environments. Reuse
  installed toolchains and shared source assets instead of copying full repos.
- Put disposable builds, renders, and logs under `dist/<task-or-experiment>/`
  or a scoped `.scratch/<task-or-experiment>/` directory inside the project.
  Create temporary paths with context-managed cleanup or a guaranteed finalizer.
  Let each job own its browser processes and close them on success and failure.
  Keep home, `/workspace`, and `/tmp` clear of scattered project folders.

## Put reusable code where the next agent can use it

| What you create | Where it belongs |
| --- | --- |
| Role-independent modeling, math, fitting, drawing, garment, rig and motion operators | Appropriate module under `base/` |
| Shared measurement, rendering, export, validation and toolchain utilities | `base/qa/` or appropriate `tools/` module |
| Experiment-specific methods, configuration, tests, notebooks and measured results | Corresponding `researches/Qn/en/` |
| Character-specific profiles, generation code and authorized inputs | `tasks/<role>/` |
| Evidence-backed guidance and reusable workflows | Appropriate `skills/design-to-3d/` reference |
| Reference provenance, download links, licenses, hashes and useful observations | `references/` |
| Curated browser-ready model previews and research presentation | `site/` |

Prefer extending an existing function or module, with tests and a readable
example, before writing another disposable script. When an exploratory script
proves useful, promote the relevant code to its proper module with the
necessary tests and documentation; preserve the experiment's runnable
configuration in its own Q/e. Make failed experiments reproducible too.

## Retention and publication

- Record source IDs/hashes, parameters, tool versions, elapsed time, scripts,
  metrics, success criteria and a small selection of result images. Keep
  reproducible source and evidence in the matching experiment or role directory;
  avoid duplicating them across folders.
- Keep the selected current/best role model, its necessary editable authoring
  project and supporting source; provide the compact approved preview needed
  by the site. Retain revisions with a concrete reproducibility, comparison
  or recovery purpose and a short provenance record.
- Keep downloaded third-party reference models in the local ignored
  `references-local/` store (or configured shared reference store), with the
  download list and license/provenance in `references/`. Publish only assets
  approved for redistribution; check repository visibility and protect credentials,
  restricted source data and incidental personal material.
- Once evidence and necessary artifacts have been archived and read back against
  exact hashes, remove reproducible intermediate outputs, redundant transport
  archives, temporary browser profiles and caches owned by the completed job.
  Preserve active inputs, unique source, canonical checkouts and archival
  receipts. For consolidation, verify dependencies and provide a path mapping
  before moving anything that another job may use.

## Finish the job

1. Check existing implementations, references and Q/e results before building.
   Match observations to the model and choose appropriate functions and part
   decomposition; test with real task/reference samples.
2. Save useful code in its proper place, record actual measured results and run
   applicable tests. Show actual before/after views for visual changes.
3. Verify the intended commit and necessary assets after sync; limit public
   repository contents to approved material. Update Q/e and skills when
   evidence supports the change.
4. At handoff, record the exact commit, selected results and remaining issues.
   Close job-owned processes; tidy project-scoped temporary output after
   confirming reproducibility and custody. Leave a clean, usable workspace.
