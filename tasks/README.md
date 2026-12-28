# Modeling benchmark tasks

Each task gives an agent an actual character design, registered reference inputs and an editable target. Compare the same input roster and required output across the agent's own modeling, shared templates and source asset packs, skills, and specialized tools. Pilot, Manju and Willow are independent character designs; their current work is an experimental baseline rather than accepted ground truth.

| Task | Focus |
|---|---|
| [Pilot](pilot/README.md) | Stylized head, optical parts and layered hair, with portable rig and motion |
| [Manju](manju/README.md) | Neutral head, face details, expressive layered hair and deformations |
| [Willow](willow/README.md) | Distinctive face and flowing hairstyle, then articulated body and wardrobe |

**Common evaluation.** Record the exact input manifest, tool/skill/template and model versions, allowed resources and elapsed modeling/human-edit time. Deliver editable authoring geometry and a standard GLB with named parts, visible material channels and any requested expression/rig interfaces. Inspect matched reference/neutral clay/toon renders across front, obliques, sides and rear; test held views separately and count uncovered uncertainty. Measure actual topology, intersections, component and interface integrity, edit locality, portable reload and supported poses. Combine numerical diagnostics with an explicit aesthetic assessment. Record failed gates and time as observed; current task baselines do not confer production acceptance.

Each folder contains `inputs/`, reference provenance, existing role-specific authoring sources, and build/export/test commands. Put reusable operators and QA in [base/](../base/README.md), and substantive comparisons in [researches/](../researches/README.md). Keep any optional source asset pack versioned/attributed so task results remain comparable.

## Registered guidance maps

Design images, multiview RGB keyframes and turntables are the primary input roster. Add optional **designer- or generator-provided camera-space normals and depth maps** registered to those same views. Keep one exact original file per modality and source variant under `inputs/views/head-bald/` (or the corresponding semantic-view folder); the role `manifest.json` lists path, exact SHA-256 and byte count, generator/design source, original source image/video and crop identities, estimated/known camera and panel layout, image encoding and uncertainty. A three-view sheet may store, for example, `normal-map-three-view.png` and `depth-map-three-view.png`. Each panel has its own source view/crop identity; derived previews, source-truth arrays and OpenCV diagnostics belong to experiment working outputs, not the original input roster.

- **Normal input:** for the common camera-space RGB convention, decode `n = 2*RGB/255−1` with +X screen-right, +Y screen-up and +Z toward camera. Record any alternative encoding explicitly; keep the valid-object mask separate, check orientation and unit-vector norm on registered visible pixels, and normalize only useful vectors. `python base/fit/guidance_maps.py normal MAP.png --panels 3 --whole --check` does the orientation and norm checks.
- **Depth input:** declare nearer/farther intensity or other encoding and the background/valid mask. A generated grayscale map usually offers relative depth/order; establish a per-view offset/scale or other calibrated depth mapping using trusted geometry, silhouette and semantic anchors, and report remaining gauge ambiguity. Exact-source calibrated linear depth, camera-z or inverse depth are distinct definitions which the manifest should distinguish.
- Use both modalities as complementary constraints on the shared editable surface, with discontinuity/visibility support and held-view validation. The measured [Q2/e9](../researches/Q2/e9/experiment.ipynb) normal gains rely on known cameras/masks and leave layer seams; [Q2/e12](../researches/Q2/e12/README.md) separates depth, normal and combined cue effects.

## Timed independent full-role practice, December 28

Each role now has one new independently authored editable WIP and same-source reader: [Pilot](pilot/studies/skills-rebuild-20261228/experiment.ipynb), [Manju](manju/studies/skills-rebuild-20261228/experiment.ipynb), [Willow](willow/studies/skills-rebuild-20261228/experiment.ipynb). They report actual first complete file, visual/rework and final proof times with per-part triangle allocation. All are scoped visual/physical rejects, not production replacements or a matched agent-effect experiment. User-guided budget prioritizes real deformation rings and redundant-area reduction rather than forcing an absolute 20k target. Later measured comparison should retain exact initial native source and quality/pose gates.
