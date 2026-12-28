# Animake

Animake studies what helps AI agents turn a design into a beautiful, editable 3D character: modeling skills, reusable templates and asset packs, specialized tools, and the agent’s own modeling capability. The current focus is stylized anime heads and hair. We compare approaches on standardized modeling tasks using actual design and multiview references, measuring visual fidelity, clean geometry, editability, deformation, and practical modeling time.

The pipeline targets a realistic workflow: a designer brings concept art to a general AI agent running primarily on **CPU + AI image generation**, with **360° turnaround video** and **GPU inference priors (e.g., Kaggle)** treated as optional enhancements rather than hard requirements. Classical geometry, numerical optimization, learned priors, differentiable rendering, and hybrid methods are all welcome and compared on the quality–complexity frontier. Three.js and lightweight CPU authoring form the minimum supported route; Blender is an optional enhanced backend. Any authoring tool may use the shared editable-asset, rendering, standard export, and QA contracts.

Visit the [interactive research progress page](https://realtaki.github.io/animake/) for character renders, actual visual comparisons, and current experiment status. See [researches/](researches/README.md) for active research questions and experiments, and [skills/design-to-3d/](skills/design-to-3d/SKILL.md) for the reusable modeling skill.

## Workflow (template route)

[Modeling skill](skills/design-to-3d/SKILL.md) · [Head and face](skills/design-to-3d/references/head-face/base-carrier.md) · [Rig and deformation](skills/design-to-3d/references/rig-expression-retopo/deformation.md) · [Toolchain versions](tools/toolchain/version-matrix.md)

1. **Generate multiview references**: Expand the design image into matched views (typically 8 orientations around the orbit plus close-ups of occluded parts; optionally a 360° turnaround video). For heads, separate neutral bald and styled-hair passes when helpful.
2. **Audit and register views**: Check for mirrored/duplicated views and yaw drift, then establish a shared camera/scale registration before fitting.
3. **Build editable geometry**: Start from coarse whole-head and major hair-layer structure, adapt topology and density to shape and deformation needs, and keep authoring representations cleanly editable (e.g., parametric cages, swept ribbons, or Blender/Python/Three.js meshes).
4. **Iterate with diagnostics**: Use the persistent Three-Live CPU path for repeated registered static contours. Check surface form in clay and wireframe, then evaluate the ordinary exported material, held views and pose/expression clearance.
5. **Share reusable operators**: Put role-independent geometry, fitting, hair, material, rig, and QA operators in `base/`, and keep character-specific profiles and inputs under `tasks/<role>/`.

## Repository layout

- `base/`: reusable, role-independent geometry, fitting, drawing, rigging, motion, web host, and QA modules.
- [`references/`](references/README.md): known-geometry benchmark metadata ([HJT catalog](references/hjt/README.md)), AI-generated reference sheets, and literature notes.
- [`researches/`](researches/README.md): research questions and numbered experiments with runnable code and measured results.
- [`tasks/`](tasks/README.md): standardized character modeling benchmarks ([Pilot](tasks/pilot/README.md), [Manju](tasks/manju/README.md), [Willow](tasks/willow/README.md)), each with its own profiles, local adapters, and `inputs/`.
- `skills/design-to-3d/`: reusable agent modeling skill, topology/deformation guide, anti-pitfall checklists, and prompt templates.
- `tools/`: shared build and QA scripts.
- `dist/` (untracked): local build outputs, exported GLBs, renders, and diagnostic boards.

### Role entry points

From the repository root:

- `npm run pilot:build` / `manju:build` / `willow:build` (likewise `:export`, `:test`)
- `npm run build:roles` and `npm run test:roles`
- `npm run check:role-inputs` verifies registered media hashes in `tasks/*/inputs/` and `references/hjt/generated/`

## Test

Use Node 26.15.1 LTS and Python 3.12+ for current CI (Node 24.24.0 is also [verified compatible](tools/toolchain/node-24-26-qualification.json)). Keep exact older runtimes for historical experiment replay.

```sh
python -m pip install -r base/qa/requirements.txt
npm ci
npm test
```

`npm test` checks that `base/` stays decoupled from `tasks/`, runs the Python topology/crossing/fitting tests, and runs the JS geometry/material QA fixtures.

Compare two neutral-rest GLBs with:

```sh
python base/qa/topology_gate.py OLD.glb NEW.glb --node Face --keep JOINTS_0 --keep WEIGHTS_0
```

Add `--keep TEXCOORD_0` when preserving UVs.

### Fast static verification

Use the [official Three-Live release](https://github.com/google/three-live/releases/tag/v2.0.1) with a local asset folder and your fixed-camera scene scripts:

```sh
python tools/qa/native-contour-batch.py --asset-dir ./dist/current-assets \
  --width 280 --height 350 --out ./dist/current-contours ./dist/cameras/*-mask.js
```

The helper opens one official Node-engine MCP process and records each actual PNG hash and timing. Pass `--cli /path/to/three-live-cli` if the executable is outside PATH. [Q9/e4](researches/Q9/e4/experiment.ipynb) measures this path on an actual Willow head. For final appearance, deformation and exported-geometry identity, use the [independent standard-viewer acceptance checks](base/qa/geometry-receipt.md). Neither the core build nor its tests requires a browser.

## Origin & License

Derived in part from Andrew DiZenzo's [anime-pilot](https://github.com/andrewtdiz/anime-pilot) (MIT). See [LICENSE](LICENSE) and [docs/licensing-and-provenance.md](docs/licensing-and-provenance.md). Keep raw third-party game binaries, credentials, and local `dist/` outputs outside Git.
