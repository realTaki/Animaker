# Animaker

Private research on an AI-generated and algorithm-assisted modeling pipeline: expand one design image to multiple reference views or video, then reconstruct high-quality, editable stylized anime geometry. Current experiments focus on heads and hair. Classical geometry, optimization, learned models, neural or differentiable rendering, and hybrids are eligible; compare evidence, not method labels. The eventual AAAA-quality ambition is aspirational, assessed by practical modeling time, aesthetic fidelity, geometry, topology, appearance, deformation and editing. Complexity is an accuracy–cost trade-off, not a low-face-count contest. Body, clothing and full-character integration are explicitly deferred. Main experimental evidence is actual authorized game-model renders, actual AI-generated multi-view images/video and independent examination concepts, not results from artificial synthetic models. Retain narrow synthetic mechanism and regression checks privately; keep shared method code and engineering tests. See the [research questions and controlled experiments](researches/README.md) for the original Q/e hierarchy, status and linked evidence; the [research protocol](skills/design-to-3d/references/inverse-modeling-research.md) defines scientific controls, provenance and frozen final evaluation examples.

## Canonical workflow

[Repository modeling skill](skills/design-to-3d/SKILL.md) · [Authoring topology and deformation](skills/design-to-3d/references/topology-and-deformation.md)

1. Start with one or two design images when needed. Generate a coherent multi-view reference, then prefer a controlled 360-degree reference video; otherwise collect at least eight distinct views around the asset. For the current head/hair research isolate a bare neutral head and a head with the intended hairstyle; use separate views for occluded features. Whole-body A-pose and dressed variants remain later work. Include useful close-ups. Record provenance or external source paths, source hashes, frame/time selection, camera, pose and scale metadata. Store only explicitly authorized design/reference inputs in the appropriate private role directory; keep original HJT assets and diagnostic outputs separate.
2. Calibrate camera and pose before measuring. Start with the neutral fully 3D bare head, then add actual hair layers and expressive components separately. Use only private known-geometry exercises for method development; independently identified final source-video concepts stay outside tuning. Compare the reference against actual rendered geometry from matching cameras; overlay silhouettes, visible feature outlines and occlusion.
3. Begin with a suitable controllable cage, not a predetermined final density; adapt and refine/sculpt topology where the observed form or deformation requires it. Track quality against actual exported triangle count, time and memory. Persist accepted [editable numeric assets](base/neutral-study/editable-asset.md) and trusted ordered identities. Use [small-cage residual propagation](base/neutral-study/cage-edit-propagation.md) only for bounded edits; independently test full-mesh intersections and affected attachments/poses because a local geometric pass is not a global collision guarantee. Freeze stable vertex correspondence, triangle winding, UVs and skin weights once topology is accepted. A vertex count match is not correspondence. Intentional remeshing creates a new version with fresh correspondence validation.
4. Iterate across registered views, retain held-out angles, and render continuous turns. Accept improvements in geometry only after unseen views and motion confirm the fit. Keep optional stylized drawing separate from the physical neutral geometry.
5. Use shared shape, fitting, hair, normal/material and rig functions; inspect the actual head/hair layers, visibility, attachment and deformation. Existing body/cloth tools are preserved for later research. Record source identifiers and reproducible evidence privately; do not hard-code a reference character’s dimensions or artwork into base or publish private reference-derived data.

## Repository layout

- `base/`: reusable geometry, rig, drawing, materials, motion, fitting, runtime and QA. No role imports or assets.
- [`references/`](references/README.md): known-geometry research and provenance; [HJT catalog](references/hjt/README.md) includes component identifiers and independent AI-generated reference sheets, not original game meshes, textures, materials, or actual source-view renders.
- [`scratch/`](scratch/README.md): independent evaluation character projects. Each owns editable source, profiles, applicable role-local adapters and tools, plus `inputs/` for verified human-provided and separately generated design references. No separate development branches are needed.
  - [Pilot](scratch/pilot/README.md) · [inputs](scratch/pilot/inputs/README.md)
  - [Manju](scratch/manju/README.md) · [inputs](scratch/manju/inputs/README.md)
  - [Willow](scratch/willow/README.md) · [inputs](scratch/willow/inputs/README.md)
- [`researches/`](researches/README.md): substantive research questions (Q), controlled experiments (e), and transparent evidence/status links, not implementation probes or raw input/output data.
- `skills/`: one canonical authoring workflow, topology guide and reusable acquisition/review prompt templates.
- `tools/`: shared, role-independent build and verification. Current role-specific entry and verification tools live inside that role directory.
- `dist/` (local, untracked): namespaced generated models, viewers, renders and audit outputs; not reference inputs. Agent-derived measurements, masks and overlays are diagnostic evidence, never substitute reference drawings.

The source roles retain prior technical milestones, not final likeness acceptance or training data. Historical independent-branch snapshots are identified by exact commit/tree in each role's migration receipt. Do not use another role as an implementation dependency. Common improvements are promoted to base only after independent validation.

### Current role entry points

From the repository root, use `npm run pilot:build`, `npm run manju:build` or `npm run willow:build`; `<role>:export` and `<role>:test` have the corresponding scoped meaning. `npm run build:roles` and `npm run test:roles` run all three. Shared `npm test` runs independently of character and reference assets. In a complete private checkout, run `npm run check:role-inputs` for the exact reference inventory and `npm run test:roles` for role-specific code and exports; these remain separate required private checks.

## Test

Node 20+ and Python 3.12: python -m pip install -r base/qa/requirements.txt; npm ci; npm test. The base graph must resolve without a role, and asset-free topology and strict crossing regression fixtures must pass. CI runs this command from a sparse checkout containing only root package files, `base/` and `tools/`; no `scratch/`, `references/` or `researches/` are required. Private CI independently runs the unchanged complete input hash check and role suite. For two neutral-rest GLB exports:
    python base/qa/topology_gate.py OLD.glb NEW.glb --node Face --keep JOINTS_0 --keep WEIGHTS_0
When stable UVs are frozen also use --keep TEXCOORD_0. The gate checks decoded indices and selected attributes, rather than vertex counts.

For an optional real WebGL material regression, install Python Playwright/Pillow/NumPy and use `CHROMIUM_PATH=/path/to/chromium python tools/qa/check-shadow-material.py`. It verifies an ordinary PCF casting box and receiving surface under two light directions, exact no-caster and shadow-disable behaviour, without a character or network service. The toon shader includes Three’s depth-packing functions only when shadows are enabled; disabled-shadow rendering retains the existing path.

## Origin

Original upstream project: Andrew DiZenzo's [anime-pilot](https://github.com/andrewtdiz/anime-pilot), MIT; [LICENSE](LICENSE) retains the upstream notice and credits original Animaker software contributions to Taki Wang. See the [licensing and provenance policy](docs/licensing-and-provenance.md) for separate asset rights, source attribution and release scope. Base from accepted Pilot 6a98a361bf20509a19c96150eb280b2be99cb9fe, independently tested garment and neutral-study methods, and the generic topology QA. Private credentials, caches, original HJT assets and generated model/QA artifacts do not belong in the repository. Authorized role-reference media live only in their individual private role directories; the main HJT catalog includes only approved metadata and independently generated reference images. Each role carries source commit and tree provenance in its migration receipt.
