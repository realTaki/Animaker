---
name: design-to-3d
description: Model, revise, or verify an editable 3D asset from concept art or multiview references. Use for characters, props and assemblies, turntable acquisition, semantic topology, layered hair and clothing, sculpting, wireframe and shaded checkpoints, deformation and GLB review.
---

# Design to usable 3D

Build one editable asset that holds up across views. Animaker's current research covers high-quality stylized anime heads and hair, from a design image through generated multiview references to editable geometry. The [research protocol](references/inverse-modeling-research.md) describes eligible methods, datasets, evaluation and complexity trade-offs. The workflow below also covers props, bodies and clothing for future use.

For a revision, preserve verified work and start at the earliest failing stage. Choose a [stage brief](references/prompt-templates.md) and follow the [checkpoint protocol](references/checkpoints.md). The [timecoded Cube to Sorin study](references/cube-to-sorin.md) illustrates how visible changes in an edited video can inform construction order.

## 1. Turn the design into usable evidence

- Establish identity, proportions, style, intended use, moving parts and distinctive features from one or two design drawings. Classify details as observed, inferred or conflicting. Record source provenance; keep original design/reference inputs separate from derived measurements and renders.
- Obtain matching multiview keyframes with a common rest pose, lens, floor, framing, scale and lighting. Include front, both profiles, three-quarter and rear anchors. Isolate mutually occluding features and record interpretations of unseen form.
- Condition a slow, single-direction 360° turn on the keyframes. Use a neutral bald-head pass and styled-hair pass for the current character study, plus close-ups; a full-body neutral A-pose and dressed variants serve later stages. For assemblies, capture intact and opened or isolated parts. Without video, obtain at least eight distinct orientations (front, ±45°, both profiles, both rear three-quarters and back) plus close-ups. Normal-map passes complement rather than increase the view count.
- Check identity, dimensions, cuts, reversals, drift and occlusion across frames. Generated references may disagree; choose the most reliable observations for each feature. Maintain authorized role inputs in `scratch/<role>/inputs/` with provenance and missing-view notes. The [HJT catalog](../../references/hjt/README.md) describes separate known-geometry studies and their source rights.

## 2. Register, then reserve views

Record units, handedness, forward/up, rest transform and projection. Estimate common scale, origin, lens, roll, pitch and yaw from stable visible features. Use one camera/pose model with justified global rigid offsets, and preserve pixel aspect and relative feature positions. Compare baseline and candidate with identical registration.

Record frame/time, estimated view, pose and confidence. Check that a turn exposes both sides: use nose direction, ear identity, asymmetric marks or equivalent prop landmarks to detect reversals or duplicate views. Obtain references for missing directions where needed and sample both sides at comparable angular spacing. Reserve entire angular ranges with guard bands before fitting. Previously inspected angles serve as regression views; record same-clip versus independent-source provenance for new held-out sets.

## 3. Author the semantic cage

Set provisional complexity levels and the [exported triangle and density evaluation](references/checkpoints.md#triangle-budget-and-density-gate) for the application. Establish coarse form, then adapt connectivity and density to shape, appearance and deformation requirements.

Draw topology diagrams to plan physical openings, feature boundaries, deformation creases and edge flow. Build an actual editable cage at a useful control resolution. For props, prioritize thickness, openings, joins, hard creases, seams, hinge axes and clearance. For characters, establish the bald head first, with orbital/lip rims and ear folds where required. Place poles away from moving features and use quads or another justified deformation-friendly layout. Inspect the actual wireframe, section cuts and a coarse turn before detail. See [topology, layers and deformation](references/topology-and-deformation.md), including the [ocular depth and closed-expression tests](references/topology-and-deformation.md#independent-ocular-depth-and-closed-expression-qa) for physical apertures.

Save the block, cage, evaluated sculpt, individual layers and posed finish separately. At each stage capture actual visible edges, neutral shading and current materials with the same cameras. Record omissions and distinguish authoring polygons from exported triangles. For Blender, the [capture helper](scripts/capture_checkpoint.py) and [usage notes](references/checkpoints.md#optional-capture-for-a-baked-blender-snapshot) support frozen snapshots.

## 4. Sculpt in locked, testable rounds

Pass the [whole-form artistic gate](references/checkpoints.md#whole-form-artistic-gate) on the bare head, then on major hair masses. Use [registered multiview diagnostics](../../base/qa/multiview-diagnostics.md) from the first real cage, including its visible wire projected onto the reference.

Shape major volumes first. Subdivide locally or revise topology where the current resolution misses observed form or deformation; retain useful quality–complexity alternatives. Pin landmarks, seams, openings and creases during optional slide/relax. For accepted geometry, version the [editable numeric source](../../base/neutral-study/editable-asset.md), ordered topology and part identities. [Bounded cage edits](../../base/neutral-study/cage-edit-propagation.md) propagate changes while preserving detailed residuals. Test full-mesh and cross-part intersections, attachments and expression/motion separately. Store the actual exported relative morph arrays; rounded endpoint sums can lose their original precision. Connectivity changes require a new topology version and binding remap.

After each sculpt round, render candidate, baseline and semantic masks/edges at identical registered cameras. Overlay source outer contours and visible interior lines (eye rims, ear, lips, apertures, seams, hinges) with:

- Color and overlap legend, frame/estimated angle, uncertainty and shared scale.
- Observed versus inferred or hidden features.
- Worst signed discrepancies, responsible parts and regressed views; distinguish width from center drift.

Use the cross-view residuals to edit one stationary shared surface. Compare neutral geometry and ink separately. Present the reference above the actual model in a second plate. The actual projected geometry and overlays form the acceptance evidence.

## 5. Assemble, articulate, shade and export

Assemble modular parts and test contact, occlusion and motion. Seat eyeballs/lids, anchor asymmetric hair at its roots/sections, and rig rest, half and full blink plus jaw and other required motions. For later body/clothing work, verify garment and limb motion. Give assemblies real pivots and check swept clearance. Compare clay, normal materials and optional ink, shadow, rim, outline or view-dependent corrections on identical cameras. Test unseen intermediate views and both rotation directions for visibility continuity.

A delivery model may trim permanently covered surfaces after approval of form and rig. Keep complete reusable authoring geometry and outfit variants; use coverage masks or switchable parts where visibility changes. Verify camera and pose coverage, hair/cloth motion, seams, continuity, exposed skin and required motion. Measure triangle savings in an independently reloaded export using the [triangle budget](references/checkpoints.md#triangle-budget-and-density-gate).

Hash and independently re-import the shipping GLB. Repeat outer/interior overlays on withheld cameras and exercise requested morphs, rigs and moving parts. Assess geometry, motion, portable appearance and optional custom rendering separately. [Indexed ribbon atlas](../../base/drawing/ribbon-atlas.md) supplies a separate texture UV set for rule-grid strands; [continuous surface pigment](../../base/neutral-study/continuous-pigment.md) supplies fixed opaque gradients on suitable indexed hosts. Verify the selected UV set, front/oblique/side/back appearances, a real animation and a second light in a standard loader. When numerical audit and browser load separately, compare the actual indexed [geometry receipt](../../base/qa/geometry-receipt.md) before capture, and verify evaluated pose, material and camera.

## Reuse and checks

Place reusable topology, fitting, materials and rig contracts in `base/`; keep instance-specific calibration, profile and artwork in the role. Make units, axes, semantic roles and art coordinates explicit. Validate shared operators with independently authored profiles.

Consult the [operator map](references/checkpoints.md#map-the-operation-to-the-repository) before adding code. Run `npm ci` and `npm test` at the repository root. For a shape-only edit on frozen skinned geometry, compare exported correspondence and applicable attributes:

```sh
python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0
```

Select attributes the asset uses and promises to preserve. Pair the correspondence check with real visual, contact and motion tests.
