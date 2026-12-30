---
name: design-to-3d
description: Model, revise, and verify editable 3D assets from designs, multiview images or turntables. Use for character form, semantic topology, layered hair, clothing, animation, materials and portable 3D export.
---

# Design to usable 3D

Create a convincing, editable model with portable geometry and motion. Choose lightweight Three.js + Three-Live or Blender 5.1+ + [official MCP](https://www.blender.org/lab/mcp-server/) ([Q9/e8](../../researches/Q9/e8/experiment.ipynb): exact iterative edits). Share camera, rest-space, semantic IDs, export and QA contracts.

## Agent-native modeling: observation + function estimation

Measure registered views and decompose the target into meaningful semantic surfaces. For a skull, face, trunk and limbs, prefer a permission-qualified editable base or original anatomical cage, then adjust measured identity, proportions, joints and local shape. For hair, garments and accessories, design independently editable pieces and choose a geometric family for each: a leaf-like brush, spline, curl, loft, panel or appropriate rigid primitive. Fit its observed controls, evaluate the local residual, combine the pieces through coherent skin, seams and layers, and verify held views and native motion. A fast proportional scaffold is an intermediate result; continue until the anatomy, silhouette details, attachments and artistic form agree. Generated views can propose missing shapes; qualify their identity, scale and visibility independently.

Use the [character shape atlas](../../references/shape-math-atlas.md) to select families, measurements, fitting objectives and evidence; the [curve/surface formulas](../../base/model/shape-math.md) and [brush profiles](../../base/model/brush-math.md) provide small editable examples. Agents can change and compose these functions, use suitable existing mesh operators, or author a better representation from the observed shape.

Diagnose three different failures: **observations** (ambiguous or inconsistent cameras/labels/depth), **representation** (the chosen family cannot express the required surface), and **estimation** (the fit misses a feasible shape under the same constraints). Use matched tests to distinguish them. Real [Q3/e15](../../researches/Q3/e15/experiment.ipynb) and [Q3/e16](../../researches/Q3/e16/experiment.ipynb) separate a thin-surface choice from native visible-depth and estimated-depth cues. The same local measurement, function fitting, topology and rig-preserving edits apply whether the starting geometry is hand-authored, a lawful reusable base, or an image-to-3D initializer.

## Choose the current stage

Read only the relevant guide and its linked references. For revisions, return to the earliest failing stage. For a first character, [find a lawful reusable starting model](../../references/character-source-catalog.md) and inspect its real topology and active controls before adapting it; the [beginner guide](references/research/beginner-modeling-methods.md) explains where to start.

| Stage | What to produce | Open when needed |
|---|---|---|
| 1. Reference inputs and camera | Stable design, registered views, visibility and reserved angles; optional normal/depth guides | [Input and camera guide](references/inputs-camera/guide.md), [calibration](references/inputs-camera/rigid-source-calibration.md), [prompt recipes](references/inputs-camera/prompt-templates.md) |
| 2. Head and face | Coherent broad form; true eye/mouth openings and ear roots; an editable feature topology | [Head from a film](references/head-face/head-from-film.md) (tool and steps), [base carrier](references/head-face/base-carrier.md), [initializers](references/head-face/initializers.md), [apertures](references/head-face/apertures.md), [ears](references/head-face/ears.md), [eyes & expression](references/head-face/eyes-and-expression.md) |
| 3. Hair | Source-based lock plan and optional color-coded multiview guide; independently fitted fringe, side and rear pieces with real layering and taper | [Layered locks](references/hair/layered-locks.md) |
| 4. Body and clothing | Connected head–neck–body proportions, limbs, garment panels and attachments | [Construction](references/body-clothing/construction.md) |
| 5. Rig, expression and retopology | Native motion and editable feature support; transferable topology and attributes | [Deformation](references/rig-expression-retopo/deformation.md) · [Mesh budget](references/rig-expression-retopo/mesh-budget.md) |
| 6. Materials and rendering | Part-aware UVs, stable pigment and deliberate light/ink | [Appearance](references/materials-render/appearance.md) |
| 7. QA, export and tools | Matched clay/wire/color, signed overlays, geometry/contact and loader evidence | [Steps a tool measures](references/qa-export-tools/measured-steps.md), [checkpoints](references/qa-export-tools/checkpoints.md), [native tools and export](references/qa-export-tools/export-and-native-tools.md) |

## Shared decisions

- **Discover and select reusable operators.** Inspect [the operator map](references/qa-export-tools/export-and-native-tools.md#map-the-operation-to-the-repository), shared model/rig/garment code and the role adapters before constructing a new primitive. Measure a new role profile, adapt suitable existing methods, and record which options are used, unneeded or pending and the next observable check. See [body/hand reuse evidence](../../references/body-module-reuse/README.md) and [per-role facial-method practice](../../references/yskim-live2d-methods.md#practical-3d-adoption-sequence).
- **Form and semantic modules first.** Establish coherent skull/face and body volumes, then edit ear, eye socket/lid, optics, lip opening/cavity, teeth/tongue and hair separately. Keep deforming skin physically continuous across anatomical joints and shared transition bands; seat independent optical, oral, hair and clothing parts using their actual attachment and clearance. Allocate density to source shape and articulation.
- **Observe rather than assume.** Separate camera/scale/pose drift from shape error. Keep observed features, occlusion and uncertainty distinct. Preserve raw designer/generator inputs alongside separately derived diagnostics. Reserve genuinely unseen angles where possible.
- **Measure instead of estimating.** Where [a tool measures the step](references/qa-export-tools/measured-steps.md) (panel fit, outlines, new crossings through a blink, guidance maps), run it and keep the number. Save your eye for style, hair masses and panels that contradict each other.
- **Iterate economically.** Use fast fixed-camera silhouette checks through the [persistent Three-Live route](../../researches/Q9/e4/experiment.ipynb) or an equivalent tool. From the first cage and after meaningful changes, overlay visible indexed wire/semantic loops and named landmark vertices directly on registered front, oblique and profile references; distinguish hidden edges. Inspect clay, base and final color. Compare the specific changed feature and its neighboring surfaces, not a single global score. Use the [registered visual-repair loop](references/qa-export-tools/checkpoints.md#registered-visual-repair-loop) to diagnose local residuals and verify other views before retaining an edit.
- **Keep a reproducible recipe, not a model per revision.** Version the generating code and parameters; record exact inputs, source conditions, seeds, tool versions and the command. Inspect temporary GLB/BLEND exports and renders in job scratch, preserve selected milestones and irreplaceable edits/evidence, and apply the [milestone retention and teardown rule](references/qa-export-tools/checkpoints.md#milestone-retention-and-teardown) after verification.
- **Preserve editability and motion.** Use shared semantic part IDs, traceable cage-to-surface mapping, native local controls, real aperture/cavity topology and component bindings. With topology changes, explicitly map UV corners, skin weights, morphs and attachment identities. Evaluate actual intermediate poses and an independent standard export reload before finishing.
- **Learn from actual complete-role reviews.** Use the [three-role retrospective practices](references/research/three-role-retrospective.md) for matched neutral/posed comparisons, local edit dependencies, separate named-clip/intended-control/stress tests, and native lineage readback. Apply the general checks to the new role while treating each prior role's fitted controls as local evidence.
- **Use evidence to choose methods.** Read the [actual Q/e index](../../researches/README.md) and [source-method map](../../references/modeling-method-inventory.md) to choose techniques. Transfer findings into skills. Check current Q/e and open PR footprints before starting; reuse existing evidence and reserve a distinct e only for a substantive comparison. Append successive measured evidence to its one current notebook, then revise the relevant skill guide.

## Further reference, only when useful

- [Semantic shape mathematics atlas](../../references/shape-math-atlas.md) and [optional curve/surface functions](../../base/model/shape-math.md): choose and estimate a geometry family from semantic measurements; use the native example to distinguish a useful shape hypothesis from an accepted final model.
- [Beginner modeling methods](references/research/beginner-modeling-methods.md) and [Cube to Sorin progression](references/research/cube-to-sorin.md): construction order and choices.
- [Production workflow study](references/research/production-methods.md), [Blender compatibility and experiment map](../../references/blender-skills-tooling-review.md), [iteration field notes](references/research/iteration-field-notes.md): practical workflow alternatives.
- [Research protocol](references/research/inverse-modeling-research.md): freeze comparisons, measure actual evidence and regenerate accepted results.

Use `base/` for shared operators, `tasks/<role>/` for role-specific work, and `npm test` for core checks. See the [operator map](references/qa-export-tools/export-and-native-tools.md#map-the-operation-to-the-repository).
