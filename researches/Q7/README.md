# Q7 — Prompting/skills alone vs. dedicated algorithms on the same AI agent

**Status:** three-arm comparison planned; one uncontrolled retrospective (`e1`), one small pilot (`e2`), one head-from-AI-pictures study (`e3`) and one study of its horizontal bands (`e4`) recorded.

**Question.** Which alignment, diagnosis, and reconstruction tasks can a strong coding agent solve using structured modeling skills and prompting alone, and where do prebuilt specialized algorithms (e.g., `Q1/e4` camera auditing, `Q3/e4` layered hair fitting, crossing gates) provide measurable gains in accuracy, editability, or speed?

**First direct comparison.** [e2](e2/experiment.ipynb): agent-tuned head numbers vs. a program that reads them off the outline. The program was about twice as close on the views it was given, but no better at an unseen angle. The exported mesh was then checked with fixed cameras: about 0.8% of height off on two closed sample characters, but 2 to 3% on the open face shells of two game characters, where the method does not fit.

**From AI pictures.** [e3](e3/experiment.ipynb): bald heads of Pilot, Manju and Willow computed from their AI sheets and turntable videos. Unused panels are mostly within 0.6 to 1.8% of height, and half a turn of video beats three frames. Its horizontal bands are the subject of e4, its doubled eye corners and the colour under the chin of [Q10/e4](../Q10/e4/experiment.ipynb).

**Horizontal bands.** [e4](e4/experiment.ipynb): the bands come from solving each height nearly alone, not from missing views from above. One smooth surface for the whole head lowers them by about half on two sample characters and keeps nose and chin. With the camera frozen, unused video frames are 1.4 to 2.4% of height off, against 0.5 to 0.7% when every frame may choose its own angle, and half a turn then beats three frames on only one of three characters. Those frozen angles were read by eye. [Q1/e5](../Q1/e5/experiment.ipynb) measures them from marks on the face instead, and the same check then gives 0.65 to 1.2%. With those angles half a turn is better than three frames on Manju, equal on Willow and worse on Pilot.

**Comparison design.** Hold the underlying agent model fixed across three arms with identical reference inputs and coding tools: (1) plain agent, (2) agent + `skills/design-to-3d/`, and (3) agent + skill + prebuilt specialized tools. Compare geometric accuracy, conflict detection, editability, wall-clock time, token/compute cost, and human intervention count on actual game-model and AI-reference benchmarks.

- [e1](e1/experiment.ipynb) (mask re-score archive): nine revisions of one agent-built Willow. The first overlay round cut contour error from 1.39% to 1.05% of height; later animation work lost most of the gain unnoticed.
- [e5](e5/README.md): do the field notes and the beginner guide help another agent? (planned).

- [e6 — Structured local diagnostics](e6/experiment.ipynb): actual previously rejected Akane ear, same65 correction proposals; regional signed residuals improve new held ear contour14.38% but true p95 only8% (3/4, rejects overall). Native source-assisted visible ear labels; no autonomous agent comparison yet. [Matched-agent plan](e6/README.md), group G6.
