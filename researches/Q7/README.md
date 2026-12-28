# Q7 — Prompting/skills alone vs. dedicated algorithms on the same AI agent

**Status:** three-arm comparison planned; one uncontrolled retrospective (`e1`) and one small pilot (`e2`) recorded.

**Question.** Which alignment, diagnosis, and reconstruction tasks can a strong coding agent solve using structured modeling skills and prompting alone, and where do prebuilt specialized algorithms (e.g., `Q1/e4` camera auditing, `Q3/e4` layered hair fitting, crossing gates) provide measurable gains in accuracy, editability, or speed?

**First direct comparison.** [e2](e2/README.md): agent-tuned head numbers vs. a program that reads them off the outline. The program was two to three times closer on the views it was given, but not at an unseen angle.

**Comparison design.** Hold the underlying agent model fixed across three arms with identical reference inputs and coding tools: (1) plain agent, (2) agent + `skills/design-to-3d/`, and (3) agent + skill + prebuilt specialized tools. Compare geometric accuracy, conflict detection, editability, wall-clock time, token/compute cost, and human intervention count on actual game-model and AI-reference benchmarks.

- [e1](e1/README.md): nine archived revisions of one agent-built Willow. The first overlay round cut contour error from 1.39% to 1.05% of height; later animation work lost most of the gain unnoticed.
