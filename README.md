# Animaker

Animaker researches an AI-assisted 3D modeling pipeline that turns one or two concept design images into multiview references and editable 3D geometry. The current focus is stylized anime heads and hair, evaluated on aesthetic fidelity, 3D geometry, clean topology, appearance, deformation, editability, and practical modeling time. Body, clothing, and full-character integration are later phases.

The pipeline targets a realistic workflow: a designer brings concept art to a general AI agent running primarily on **CPU + AI image generation**, with **360° turnaround video** and **GPU inference priors (e.g., Kaggle)** treated as optional enhancements rather than hard requirements. Classical geometry, numerical optimization, learned priors, differentiable rendering, and hybrid methods are all welcome and compared on the quality–complexity frontier. Three.js and lightweight CPU authoring form the minimum supported route; Blender is an optional enhanced backend. Any authoring tool may use the shared editable-asset, rendering, standard export, and QA contracts.

Visit the [interactive research progress page](https://realtaki.github.io/Animaker/) for character renders, actual visual comparisons, and current experiment status. See [researches/](researches/README.md) for active research questions and experiments, and [skills/design-to-3d/](skills/design-to-3d/SKILL.md) for the reusable modeling skill.

## Workflow (template route)

[Modeling skill](skills/design-to-3d/SKILL.md) · [Topology and deformation](skills/design-to-3d/references/topology-and-deformation.md)

1. **Generate multiview references**: Expand the design image into matched views (typically 8 orientations around the orbit plus close-ups of occluded parts; optionally a 360° turnaround video). For heads, separate neutral bald and styled-hair passes when helpful.
2. **Audit and register views**: Check for mirrored/duplicated views and yaw drift, then establish a shared camera/scale registration before fitting.
3. **Build editable geometry**: Start from coarse whole-head and major hair-layer structure, adapt topology and density to shape and deformation needs, and keep authoring representations cleanly editable (e.g., parametric cages, swept ribbons, or Blender/Python/Three.js meshes).
4. **Iterate with diagnostics**: Compare registered projections, wireframes, clay shading, and stylized materials separately; evaluate held-out views and pose/expression clearance before finalizing.
5. **Share reusable operators**: Put role-independent geometry, fitting, hair, material, rig, and QA operators in `base/`, and keep character-specific profiles and inputs under `scratch/<role>/`.

## Repository layout

- `base/`: reusable, role-independent geometry, fitting, drawing, rigging, motion, web host, and QA modules.
- [`references/`](references/README.md): known-geometry benchmark metadata ([HJT catalog](references/hjt/README.md)), AI-generated reference sheets, and literature notes.
- [`researches/`](researches/README.md): research questions (`Q1`–`Q8`) and experiments (`e1`–`e4`) with code and measured results.
- [`scratch/`](scratch/README.md): independent character studies ([Pilot](scratch/pilot/README.md), [Manju](scratch/manju/README.md), [Willow](scratch/willow/README.md)), each with its own profiles, local adapters, and `inputs/`.
- `skills/design-to-3d/`: reusable agent modeling skill, topology/deformation guide, anti-pitfall checklists, and prompt templates.
- `tools/`: shared build and QA scripts.
- `dist/` (untracked): local build outputs, exported GLBs, renders, and diagnostic boards.

### Role entry points

From the repository root:

- `npm run pilot:build` / `manju:build` / `willow:build` (likewise `:export`, `:test`)
- `npm run build:roles` and `npm run test:roles`
- `npm run check:role-inputs` verifies registered media hashes in `scratch/*/inputs/` and `references/hjt/generated/`

## Test

Requires Node 20+ and Python 3.12+:

```sh
python -m pip install -r base/qa/requirements.txt
npm ci
npm test
```

`npm test` checks that `base/` stays decoupled from `scratch/`, runs the Python topology/crossing/fitting tests, and runs the JS geometry/material QA fixtures.

Compare two neutral-rest GLBs with:

```sh
python base/qa/topology_gate.py OLD.glb NEW.glb --node Face --keep JOINTS_0 --keep WEIGHTS_0
```

Add `--keep TEXCOORD_0` when preserving UVs. For an optional WebGL shadow-material check (requires Playwright, Pillow, NumPy):

```sh
CHROMIUM_PATH=/path/to/chromium python tools/qa/check-shadow-material.py
```

## Origin & License

Derived in part from Andrew DiZenzo's [anime-pilot](https://github.com/andrewtdiz/anime-pilot) (MIT). See [LICENSE](LICENSE) and [docs/licensing-and-provenance.md](docs/licensing-and-provenance.md). Keep raw third-party game binaries, credentials, and local `dist/` outputs outside Git.
