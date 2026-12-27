# Q7 — Prompting/skills alone vs. dedicated algorithms on the same AI agent

**Status:** planned.

**Question.** Which alignment, diagnosis, and reconstruction tasks can a strong coding agent solve using structured modeling skills and prompting alone, and where do prebuilt specialized algorithms (e.g., `Q1/e4` camera auditing, `Q3/e4` layered hair fitting, crossing gates) provide measurable gains in accuracy, editability, or speed?

**Comparison design.** Hold the underlying agent model fixed across three arms with identical reference inputs and coding tools: (1) plain agent, (2) agent + `skills/design-to-3d/`, and (3) agent + skill + prebuilt specialized tools. Compare geometric accuracy, conflict detection, editability, wall-clock time, token/compute cost, and human intervention count on actual game-model and AI-reference benchmarks.
