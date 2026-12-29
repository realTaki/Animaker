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

Choose one authoritative home for each artifact; keep other copies only for a
specific transfer, review or recovery need.

| Storage tier | Authoritative contents |
| --- | --- |
| GitHub repository | Versioned code, skills, configuration, tests, Q/e protocols, source provenance and source-safe results/evidence; selected current/best role model, approved editable authoring project and compact site preview. Publish only material approved for that repository and its audience. |
| Machine project workspace | Private licensed/reference originals, necessary editable private source, unaccepted candidates, unique private evidence and active job inputs. Keep these in project-scoped ignored storage (reference originals in `references-local/` or a configured shared reference store); use `dist/` and `.scratch/` for disposable outputs. |
| Library (materials space) | User-facing final deliverables and actual cross-machine handoffs. It is not a second project repository or a default backup for intermediate work. |

- Record source IDs/hashes, parameters, tool versions, elapsed time, scripts,
  metrics, success criteria and a small selection of result images. Keep
  reproducible evidence in the matching experiment or role directory, not
  duplicated across tiers. Record reference downloads, licenses and provenance
  in `references/`; keep restricted raw data, credentials and incidental
  personal material private. Retain revisions for a concrete reproducibility,
  comparison or recovery purpose, with a short provenance record.
- For an actual handoff, transfer a manifest with the exact hashes, intended
  receiving environment and provenance. Verify the recipient's extracted files
  and destination commit or authoritative private source against the manifest;
  retain the compact custody receipt, including the restored location and any
  reconstruction mapping needed by the next agent.
- Close the transfer after verified stable custody. Within the user's approved
  retention scope, retire redundant temporary transport copies, including
  Library handoff copies, reproducible intermediate outputs, browser profiles
  and caches when no job depends on them. Retain user-facing final deliveries
  and unique evidence until explicitly authorized otherwise. Preserve active
  inputs, canonical checkouts and archival receipts; verify dependencies and
  exact hashes before removing copies, and provide a path mapping before moving
  anything another job may use.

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
