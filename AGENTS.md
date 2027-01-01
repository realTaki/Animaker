# Animake agent working agreement

Read this file, the root README, and the relevant modeling skill before starting.
Treat this repository as the shared project workspace: keep useful work easy for
the next agent to find, run, and improve.

## One project, one repository

- Work from the existing Animake checkout on the assigned machine. On Phoenix,
  the single formal checkout is `/workspace/animake`; do not create permanent
  Animake project roots under home, elsewhere in `/workspace`, or in `/tmp`.
  Before starting, confirm the host, Git root, branch/status, and available
  bytes on the working filesystem (e.g. `df -B1 .` on Linux).
- Use the existing project workspace for parallel work. Assign each job its own
  branch and, when needed, a scoped Git worktree under the project's
  `.worktrees/` area. Prefer the managed isolated cloud environment for an
  authorized new Codex task. On each project machine, reuse one shared installed
  toolchain (for example, the project's `.venv/` and `node_modules/`) and shared
  source assets. Start experiment work in its own Q/e and character work in its
  own Task; do not copy full repos or set up redundant per-job environments.
- Before starting an actual job, record a compact private task receipt in its
  existing project scope: responsible agent/session, assigned host and
  canonical working directory/worktree, scoped output path and expected
  deliverable. For running services or long-lived commands, also record the
  run identity (PID and start identity/process group, or service unit).
  At handoff or stop, update the responsible owner and terminal state,
  verify actual outputs/process status, and close the job-owned processes.
  Keep the receipt discoverable while the job or its milestone is retained.
- Put disposable builds, renders, logs, review caches and transport staging
  under `dist/<task-or-experiment>/` or scoped `.scratch/<task-or-experiment>/`.
  For necessary private experiment and role custody, use the owning ignored
  `.scratch/researches/Qn/en/` or `.scratch/tasks/<role>/` scope. Keep genuinely
  shared sources in their one authoritative reference store and ambiguous
  historical artifacts in one historical custody with a direct path lookup.
  Create temporary paths with context-managed cleanup or a guaranteed finalizer.
  Let each job own its browser processes and close them on success and failure.
  Keep Git-managed metadata separate: never put build, review, cache or transport
  payloads in `.git` or the common Git directory. The Phoenix common store at
  `.scratch/git-common.git` is persistent repository metadata, **not** disposable
  scratch; confirm its location with `git rev-parse --git-common-dir`.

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
| Machine project workspace | Private licensed/reference originals, necessary editable private source, active candidates and job inputs, and unique private evidence. Keep authoritative private material in project-scoped ignored storage (reference originals in `references-local/` or a configured shared reference store); use `dist/` and `.scratch/` for disposable outputs. |
| Library (materials space) | User-facing final deliverables and actual cross-machine handoffs. It is not a second project repository or a default backup for intermediate work. |

- Record source IDs/hashes, parameters, tool versions, elapsed time, scripts,
  metrics, success criteria and a small selection of result images. Keep
  reproducible evidence in the matching experiment or role directory, not
  duplicated across tiers. Record reference downloads, licenses and provenance
  in `references/`; keep restricted raw data, credentials and incidental
  personal material private.
- **Version the recipe, not every generated model.** The generating code,
  parameters and configuration at an exact commit are the source of truth for
  scripted edits (including a changed or commented-out operation). For a
  retained milestone record the generation command, exact source/input
  identities and hashes, seeds when applicable, tool/dependency versions and
  output identity. Keep the actual required input bytes in lawful custody:
  original references and generated views used as observations may not be
  recoverable from a prompt or seed.
  Label inferred views separately from independently observed geometry.
- **Archive at meaningful milestones only.** Keep authorized originals and
  irreplaceable editable/manual changes, selected current/best, final and
  user-approved (or delivered) models, and the exact material formal Q/e
  evidence required to reproduce or verify a result, including negative
  results. Retain a compact milestone receipt linking its recipe, inputs,
  verification/acceptance and authoritative artifacts. A routine shape
  iteration, rollback point or export is not by itself an archival milestone.
  Do not accumulate full GLB/BLEND histories or binary diffs of every change;
  use Git history and parameters for reversible scripted work.
- Generate intermediate models, renders and caches in rolling job scratch
  rather than copying them into permanent history. At a milestone or job close,
  verify the recipe and input custody by regenerating a needed output and
  checking its recorded identity or deliberately specified geometry/QA
  equivalence. Where exact replay is not established or an edit is not
  scripted, preserve the necessary unique native/manual state or evidence.
  Never substitute an approximate replay for a required exact benchmark asset.
  Then retire replaceable temporary outputs within the approved retention
  scope once their consumers, handoffs and evidence requirements are satisfied.
- For an actual handoff, sync only selected code, approved assets and necessary
  evidence from the isolated environment; do not transfer a second repo,
  toolchain, restricted source collection or reproducible caches by default.
  Transfer a manifest with the exact hashes, intended receiving environment
  and provenance. Verify the recipient's extracted files and destination commit
  or authoritative private source against the manifest; retain the compact
  custody receipt, including the restored location and any reconstruction
  mapping needed by the next agent.
- Close the transfer after verified stable custody. Within the user's approved
  retention scope, retire redundant temporary transport copies, including
  Library handoff copies, reproducible intermediate outputs, browser profiles
  and caches when no job depends on them. Retain user-facing final deliveries
  and unique evidence until explicitly authorized otherwise. Preserve active
  inputs, canonical checkouts and archival receipts; verify dependencies and
  exact hashes before removing copies, and provide a path mapping before moving
  anything another job may use.
- Before retiring a worktree or independent checkout, inspect active jobs,
  `git worktree list --porcelain`, branch/commit custody, dirty and untracked
  files and unique refs. Preserve unresolved or active work; use Git-native
  worktree removal only after clean/merged and authoritative custody checks.
  Do not remove independent Git metadata unless all required refs and unique
  files have verified stable custody.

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
   Close job-owned processes and complete the retention/custody checks above.
   Measure before/after free bytes on the same filesystem(s), record the removed
   allocation and remaining job-owned paths with reasons for retention. Identify
   concurrent usage if it affects the free-space delta; moving a directory on
   the same filesystem is not reclaimed disk. Leave a clean, usable workspace.
