# Animaker

Animaker researches an AI-assisted modeling pipeline that turns a design image into multiview references and editable 3D geometry. The current focus is stylized anime heads and hair. The long-term aim is AAAA-quality characters, evaluated through aesthetic fidelity, geometry, topology, appearance, deformation, editability and practical modeling time. Classical geometry, optimization, learned models, neural rendering and hybrid methods are candidates. Model complexity follows the quality–cost frontier.

Explore the [research questions and experiments](researches/README.md) and [evaluation protocol](skills/design-to-3d/references/inverse-modeling-research.md). Current studies use authorized game-model observations, AI-generated multiview references and independent evaluation designs. Synthetic mechanism checks stay in the private research record; asset-free engineering tests remain part of the core. Body, clothing and complete-character integration are later phases.

## Workflow

[Modeling skill](skills/design-to-3d/SKILL.md) · [Topology and deformation](skills/design-to-3d/references/topology-and-deformation.md)

1. Expand one or two designs into matched multiview references, preferably a controlled 360° turn. Collect at least eight distinct orientations without video, plus isolated or close views of occluded features. For heads, capture neutral bald and styled-hair passes. Record provenance, hashes, frame/time, camera, pose and scale.
2. Calibrate common cameras. Compare registered source contours and visible feature lines with actual mesh projections. Develop methods on known-geometry exercises and evaluate final designs on a frozen separate set.
3. Author a semantic cage; adapt connectivity and density to shape and deformation. Track exported triangles, time and memory. Save [editable numeric assets](base/neutral-study/editable-asset.md) and ordered topology/bind identities; version remeshing separately. Use [small-cage residual propagation](base/neutral-study/cage-edit-propagation.md) for bounded edits with independent full-mesh, attachment and pose tests.
4. Establish the whole neutral bald head, then major physical hair layers. Evaluate held angles, continuous turns and motion. Compare clay geometry, standard materials and optional stylized drawing separately.
5. Share geometry, fit, hair, material, normal and rig operators in `base/`; preserve role-specific dimensions and artwork in each instance. Independently verify the exact exported model.

## Repository layout

- `base/`: reusable geometry, rig, drawing, materials, motion, fitting, runtime and QA. Role-independent contracts.
- [`references/`](references/README.md): known-geometry research and provenance; [HJT catalog](references/hjt/README.md) contains shareable component metadata and independent AI-generated sheets; restricted originals remain in the private research record.
- [`scratch/`](scratch/README.md): independent evaluation character projects. Each owns editable source, profiles, applicable role-local adapters and tools, plus `inputs/` for verified human-provided and separately generated design references.
  - [Pilot](scratch/pilot/README.md) · [inputs](scratch/pilot/inputs/README.md)
  - [Manju](scratch/manju/README.md) · [inputs](scratch/manju/inputs/README.md)
  - [Willow](scratch/willow/README.md) · [inputs](scratch/willow/inputs/README.md)
- [`researches/`](researches/README.md): substantive research questions (Q), controlled experiments (e), and linked controlled evidence and status.
- `skills/`: one canonical authoring workflow, topology guide and reusable acquisition/review prompt templates.
- `tools/`: shared, role-independent build and verification. Current role-specific entry and verification tools live inside that role directory.
- `dist/` (local, untracked): namespaced generated models, viewers, renders and audit outputs; and diagnostic data, separate from original reference inputs.

Role directories retain technical milestones with migration commit/tree provenance. Keep instances independent and validate common improvements against separate profiles before sharing them in base.

### Current role entry points

From the repository root, use `npm run pilot:build`, `npm run manju:build` or `npm run willow:build`; `<role>:export` and `<role>:test` have the corresponding scoped meaning. `npm run build:roles` and `npm run test:roles` run all three. Shared `npm test` runs independently of character and reference assets. In a complete private checkout, run `npm run check:role-inputs` for the exact reference inventory and `npm run test:roles` for role-specific code and exports; these remain separate required private checks.

## Test

Node 20+ and Python 3.12: python -m pip install -r base/qa/requirements.txt; npm ci; npm test. The shared tests verify role-independent imports, topology and strict crossings. CI runs this command from a sparse checkout containing only root package files, `base/` and `tools/`; no `scratch/`, `references/` or `researches/` are required. Private CI independently runs the unchanged complete input hash check and role suite. Compare two neutral-rest GLBs with:

```sh
python base/qa/topology_gate.py OLD.glb NEW.glb --node Face --keep JOINTS_0 --keep WEIGHTS_0
```

Add `--keep TEXCOORD_0` for frozen UVs. The check compares decoded indices and selected attributes.

For an optional real WebGL material regression, install Python Playwright/Pillow/NumPy and use `CHROMIUM_PATH=/path/to/chromium python tools/qa/check-shadow-material.py`. It verifies an ordinary PCF casting box and receiving surface under two light directions, exact no-caster and shadow-disable behaviour, without a character or network service. The toon shader includes Three’s depth-packing functions only when shadows are enabled; disabled-shadow rendering retains the existing path.

## Origin

Original upstream project: Andrew DiZenzo's [anime-pilot](https://github.com/andrewtdiz/anime-pilot), MIT; [LICENSE](LICENSE) retains the upstream notice and credits original Animaker software contributions to Taki Wang. See the [licensing and provenance policy](docs/licensing-and-provenance.md) for separate asset rights, source attribution and release scope. Base from accepted Pilot 6a98a361bf20509a19c96150eb280b2be99cb9fe, independently tested garment and neutral-study methods, and the generic topology QA. Keep credentials, caches, original HJT assets and generated outputs outside Git; see the linked policy for asset provenance and release scope. Each role records source commit/tree provenance in its migration receipt. The [history provenance map](docs/history-provenance.md) resolves historical source IDs after the owner-approved history cleanup.
