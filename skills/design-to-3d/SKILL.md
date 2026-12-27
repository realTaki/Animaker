---
name: design-to-3d
description: Model, revise, or verify an editable 3D asset from concept art or multiview references. Use for characters, props and assemblies, turntable acquisition, semantic topology, layered hair and clothing, sculpting, wireframe and shaded checkpoints, deformation and GLB review.
---

# Design to usable 3D

Build one editable asset that holds up across views. Keep drawn or toon effects optional. For revisions, preserve verified work and start at the earliest failing stage. Select a [stage brief](references/prompt-templates.md) and use the [checkpoint protocol](references/checkpoints.md) to make the result reproducible.

For an edited modeling video, distinguish visible changes, caption claims and proposed techniques. Use [the timecoded Cube to Sorin study](references/cube-to-sorin.md) as an example. A staged reveal can teach an order of operations even when it cannot supply registered views or source connectivity.

## 1. Turn the design into usable evidence

- Start from **one or two design drawings**: establish identity, style, proportions, intended use, moving parts and features which must not change. A concept drawing is a design anchor, **not** a calibrated modeling reference. Label observed, inferred and conflicting details. Keep source permissions and private media outside shared code.
- Generate or obtain matching **multiview reference keyframes** before attempting a turn. Include the front, both sides, three-quarter and rear anchors; specify common rest pose, lens, floor, framing, scale and lighting. Get separate passes for features that occlude one another. When the design leaves unseen forms ambiguous, record the interpretation rather than presenting it as observation.
- Condition a slow, silent **360° turn** on those keyframes. Prefer multiple layer-specific turns: for a character, bald neutral head, head with styled hair, full-body neutral A-pose and exposed base versus dressed variants where needed. For a prop/assembly, use the intact object plus removable covers, an open hinge or an isolated mechanism as appropriate. If video cannot be obtained, use **at least eight distinct orientations** (front, ±45°, both profiles, both rear three-quarters, back) plus targeted close-ups. A duplicate angle or normal-map pass is not another orientation.
- Check identity and dimensions between generated frames, and tag cuts, reversals, drift and impossible occlusions. These are reference hypotheses, not a scan of a physically exact model. For conflicting views choose the most reliable source for the particular feature. Do not copy protected or private reference material into the repository.

## 2. Register, then reserve views

Record units, handedness, forward/up, rest transform and camera projection. Estimate common scale, origin, lens, roll, pitch and yaw using stable visible features; the clip timestamp is not an angle. Prefer a single camera/pose model, allowing measured global rigid offsets where justified. Do not level each eye line separately, stretch reference pixels anisotropically, or refit the baseline and candidate differently. Record each selected frame/time, view, approximate pose and confidence. For dense turns verify that the recorded clip actually exposes both sides: a generated “360°” can reverse after the rear view and retrace the same side. Track visible nose-tip direction, ear identity and asymmetric marks or equivalent prop landmarks; a repeated side is not an opposite-side observation. Mark missing directions unobserved and obtain another reference when needed, then sample both sides at broadly comparable angular spacing. Reserve whole angular ranges with guard bands *before fitting*. Repeatedly inspected held-out views cease to be blind: reserve a new audit set and disclose whether it comes from the same clip.

## 3. Turn topology intent into a real low-poly object

After calibration, generate or draw **reference topology diagrams** that mark physical openings, feature boundaries, deformation creases and proposed edge flow. Then author the **actual editable low-poly cage**. A topology illustration cannot prove real mesh connectivity. For props, prioritize wall thickness, openings, joins, hard creases, seams, hinge axes and relative part clearance. For characters, block the unclothed form and inspect the bald head independently. Make real orbital/lip rims and ear folds where required. Use quads or another justified layout where it must bend, with poles away from deformation zones. Verify the actual wireframe, section cuts and a coarse turn before shading or detailing. See [topology, layers and deformation](references/topology-and-deformation.md).

Save the block, semantic cage, each evaluated sculpt, component layers and posed finish separately. At each applicable stage capture **actual visible mesh edges, neutral shading and current materials** on the same cameras. Keep authoring faces distinct from tessellated exports. Record what each capture omits. For a frozen Blender copy, the [optional capture helper](scripts/capture_checkpoint.py) and [usage notes](references/checkpoints.md#optional-capture-for-a-baked-blender-snapshot) provide one route.

## 4. Sculpt in locked, testable rounds

Shape major volumes on the low-poly cage. Subdivide locally and sculpt only where a lower resolution cannot express the measured turn. Pin landmarks, seams, openings and creases if using optional constrained slide/relax. For a previously accepted mesh, keep versioned [editable numeric source](../../base/neutral-study/editable-asset.md) and trusted topology/part identity; [bounded cage edits](../../base/neutral-study/cage-edit-propagation.md) preserve the existing high-detail residual but do not guarantee nonlocal or cross-part clearance. Independently run whole-mesh intersection checks, affected physical attachments and real expression/motion tests. Actual exported relative morph arrays must be preserved explicitly, not assumed recoverable from rounded endpoint sums. Keep the form stationary across cameras. Revisions that change connectivity require an explicit topology version and binding remap; preserving vertex count alone does not preserve correspondence.

**Mandatory contour overlay after every sculpt round:** render the candidate, baseline and semantic masks or edge IDs in the *same* registered cameras. Overlay reference **outer contours and visible interior feature lines** (eye rims/ear/mouth; a prop’s aperture edge/seam/hinge, etc.) against the real mesh projections. Use an explicit color legend, overlap color, frame/estimated angle, view uncertainty and shared scale. Separate visible lines from inferred or hidden features. Record the worst signed discrepancies, which part/feature changed and which views regressed; distinguish width from center drift. Use cross-view residuals to edit a single shared surface, never separate shapes for each frame. Compare neutral geometry and ink separately before interpreting a stroke as a geometric edge. Also deliver a legible two-row plate, original reference above / actual render below. An image-to-image repaint, predicted cage points, or two-row plate alone cannot substitute for the overlay.

## 5. Assemble, articulate, shade, export

Assemble modular parts and test contact, occlusion and motion. For a character, seat eyeballs/lids, fit clothing to the body, anchor asymmetric hair by roots and sections, then rig rest/half/full blink, jaw, hands, cloth and hair. For a prop, articulate real pivots or articulated clearances when relevant; a static object does not need a skeleton. Compare unshaded/neutral geometry, normal materials and optional drawn outlines or view-dependent corrections on identical cameras. Test unseen intermediate views and rotation both ways: no popping, reversing highlights or disappearing outlines.

Export and hash the exact shipping model. Re-import with an independent standard loader; render **the actual GLB** at the withheld cameras, with the same mandatory outer/inner contour overlays, and exercise any requested rig, expressions and moving parts. Report visible mismatches, which features/angles were testable, and what changes without a custom runtime. Accept the geometry, motion, appearance and optional renderer independently. For rule-grid strand charts, [indexed ribbon atlas](../../base/drawing/ribbon-atlas.md) can preserve geometry while generating a separate texture UV set. For fixed opaque gradients/highlights on an actual indexed host, use [continuous surface pigment](../../base/neutral-study/continuous-pigment.md) when the existing topology and parent attributes are suitable. A custom shader or HTML capture alone is not a portable material proof: independently load the exact standard asset, verify the selected texture UV set, front/oblique/side/back appearance, a real animation and a second light. If a browser capture and numerical audit load separately, compare the actual named indexed [geometry receipt](../../base/qa/geometry-receipt.md) before drawing or saving images; record whether it is neutral-local or evaluated-pose, and verify pose/material/camera independently.

## Reuse and checks

Put reusable topology, fit operators, materials and rig contracts in `base/`; place the calibration instance and its measured/style parameters in `reference/` and use the same contracts for a new instance in `scratch/`. Keep units, frame axes, semantic geometry roles and art coordinates explicit. A second asset of the same class must not require changes to the core or copies of the first asset’s dimensions.

Consult the [operator map](references/checkpoints.md#map-the-operation-to-the-repository) before adding code. Run `npm ci` on a fresh checkout and `npm test` from the repository root. For a shape-only edit on a frozen skinned mesh, compare exported correspondence with the relevant attributes.

```sh
python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0
```

Request only attributes the asset actually uses and that the release promises to preserve. This check cannot certify meaningful edge flow or good visual fit.
