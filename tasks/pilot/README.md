# Pilot

Editable Pilot character study with portable GLB export, optical parts, and hair/garment setup.

- [Reference inputs](inputs/README.md) · [manifest](inputs/manifest.json)
- [Migration history](MIGRATION.md) · [modeling skill](../../skills/design-to-3d/SKILL.md)
- [Actual carrier and registration study](studies/carrier-structure/README.md): three rejected structural edits and the shared camera-depth correction.

**Benchmark objective.** Reconstruct the recognizable head, eyes and layered hair from the registered Pilot design, retaining an editable rest cage and standard portable expression/motion output. Evaluate using the [common task contract](../README.md) and the exact registered inputs.

From the repository root:

```sh
npm run pilot:build
npm run pilot:export
npm run pilot:test
```

Build outputs write to untracked `dist/pilot/`. Historical snapshot commit: `a06050725706ba0107dccb9aa11911869aeae24f` (tree `88247606499421f2bb7871795514e0de51cfb8cd`).


- [Independent full-character practice rebuild · Dec 28 WIP](studies/skills-rebuild-20261228/experiment.ipynb): actual source-grounded new editable GLB, recorded build/review time and physical/matched-view evidence. Rejected for production/art; current role default is unchanged.

- [Whole-turn head registration and coarse study](../../researches/Q7/e3/experiment.ipynb): the former head preview remains an archived research record; the home presentation selects the most representative available assembled role.

- [Second practical rebuild + scoped local hair correction · Dec 29 WIP](studies/practical-round2-20261229/experiment.ipynb): actual same-view native source, body/face/hair/rig, clearly separated prior-assisted controls and sampled terminal repair; one current executed reader, no production/default change. See [source and replay lineage](studies/practical-round2-20261229/README.md).
