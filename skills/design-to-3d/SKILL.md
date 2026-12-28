---
name: design-to-3d
description: Model, revise, or verify an editable 3D asset from concept art or multiview references. Use for characters, props and assemblies, turntable acquisition, semantic topology, layered hair and clothing, sculpting, wireframe and shaded checkpoints, deformation and GLB review.
---

# Design to usable 3D

Build an editable 3D asset that holds up across views. Animake currently focuses on stylized anime heads and hair from concept art and AI-generated multiview references. The standardized tasks evaluate what an agent can achieve with its own modeling, shared templates, source asset packs and specialized tools; the workflow also extends to props, bodies, and clothing.

**Tooling note:** This skill provides a concrete **template route** designed for general AI agents and non-expert 3D workflows (defaulting to static multiview AI images + CPU scripts, with optional 360° video or GPU priors). Three.js and lightweight CPU authoring form the supported baseline; Blender is an optional enhanced backend for native mesh editing, UVs, rigging, modifiers and simulation. Choose the modeling tools best suited to the task, including your own. Keep the shared editable-asset contracts, standard export, neutral and toon rendering, and measured QA consistent across backends. [Q9/e1](../../researches/Q9/e1/experiment.ipynb) compares real local Three.js operators; [Q9/e4](../../researches/Q9/e4/experiment.ipynb) supports the routine persistent native Three-Live MCP route for repeated static contour verification; use an ordinary independent viewer at the appearance and motion milestones; the [Blender compatibility study](../../references/blender-skills-tooling-review.md) illustrates resolved export-scope and runtime checks for an optional DCC workflow.

For a revision, keep verified work and restart at the earliest failing stage. Choose important methods using the [actual Q/e evidence](../../researches/README.md): select the experiment that matches the observed geometry, camera or tool conditions, then adapt its measured result to the current target. Turn actual research findings into practical skill guidance. When a workflow fails or an important recommendation remains uncertain, turn the observed problem into a targeted real-data experiment, then bring the measured finding back to the skill. See [prompt templates](references/prompt-templates.md), [stage checklists](references/checkpoints.md), [topology and deformation](references/topology-and-deformation.md), [source-camera calibration](references/rigid-source-calibration.md), the [research protocol](references/inverse-modeling-research.md), and the [field notes from a nine-revision build](references/iteration-field-notes.md) for working with a non-expert. Use the [production workflow lessons](references/checkpoints.md#7-character-forge-case-study--what-transfers) when a character will be textured and animated. The timecoded [Cube to Sorin study](references/cube-to-sorin.md) is a useful reference for choosing a construction order.

## 1. Turn the design into usable references

- Identify proportions, style, moving parts, and distinctive features from one or two design images. Note which details are clearly visible, inferred, or conflicting across drawings.
- Generate matched multiview keyframes with consistent rest pose, lens/projection, framing, scale, and neutral lighting: front, ±45°, both profiles (±90°), both rear three-quarters (±135°), and back (at least 8 distinct orientations), plus close-ups of occluded parts (ears, eye sockets, hair layering). For heads, a neutral bald pass and a styled-hair pass are usually easiest to fit separately.
- Optional: condition a slow, single-direction 360° turnaround on the registered keyframes. Supply matched per-view **camera-space normal maps and relative depth maps** when available from the designer or an image generator. Match original framing, pose, masks and view identity. Normals encode local surface orientation; depth encodes position/order along a view ray. Give each map an explicit channel/sign convention and depth gauge; use the original RGB views as the alignment anchor, then check reliability before combining these complementary constraints. See the [registered guidance-map input contract](../../tasks/README.md#registered-guidance-maps), [actual normal integration Q2/e9](../../researches/Q2/e9/experiment.ipynb) and [paired depth/normal study Q2/e12](../../researches/Q2/e12/README.md).
- **Common pitfalls to catch early**: AI multiview sheets and videos frequently mirror or repeat one side (e.g., 315° duplicating 45°), reverse rotation direction, drift in focal length/head scale, or hallucinate rear skull thickness on an open shell. Use nose direction, ear identity, and asymmetric bangs/accessories to detect flips and duplicate panels before fitting. A mirror-versus-direct outline comparison is a useful quick clue for two truly opposite orthographic views of the same rigid pose; confirm side identity with the visible features across the sheet, and retain ambiguous cases. For a quick first test, run `python base/qa/opposite_views.py SHEET.png --a x0,y0,x1,y1 --b x0,y0,x1,y1` on each pair of panels 180° apart.

## 2. Register cameras and separate evaluation views

- Establish explicit conventions upfront: units, handedness, forward/up axes, rest transform, and projection (orthographic vs. perspective).
- Estimate shared scale, origin, and camera angles from stable visible features across views. Keep pixel aspect ratio and relative feature proportions fixed, and compare baseline vs. candidate under identical camera registration so shape changes stay distinct from camera shifts.
- Before fitting, set aside whole contiguous angle ranges with guard bands on either side. These reserved views give an honest check of how well the shared shape generalizes. Previously inspected angles remain useful as regression checks. [Q1/e1](../../researches/Q1/e1/experiment.ipynb) shows why independent source evidence matters before accepting a camera correction; [Q1/e4](../../researches/Q1/e4/experiment.ipynb) tests confidence weighting and boundary support on genuine generated views.

## 3. Author an editable semantic base

- Choose target complexity from the quality–cost frontier, distinguishing authoring polygons (quads/control cages) from exported triangles. See [triangle complexity and density](references/checkpoints.md#3-triangle-complexity-and-density) for how to count them.
- Plan semantic edge flow before detailing: physical openings (eye sockets, mouth), feature boundaries (brow, nose bridge, jaw, ear attachment), and deformation loops. Place poles away from eyelid folds, mouth corners, and critical silhouettes.
- For characters, build and verify the **bare head** first. Sketch the hairstyle’s part, visible flow and front/side/rear overlap from the reference, then lay out a small set of independently editable main locks. Inspect the actual wireframe, cross-sections and coarse turnaround before subdividing. See [layered hair construction](references/topology-and-deformation.md#hair-and-layered-strips) for a practical curved-piece workflow. The [face-family study](../../researches/Q2/e6/experiment.ipynb) supports shared semantic topology with editable local variations, and the [Willow continuous-carrier study](../../tasks/willow/studies/semantic-face-patch/README.md) demonstrates locally cutting actual apertures while retaining unrelated skin triangles.
- New to modeling? [Modeling methods for beginners](references/modeling-methods.md) says what to build each part from (head rows, separate hair locks, cloth between edge lines, joints, shading, ink), with runnable helpers and a label on what was measured.
- Keep coarse cages, refined surfaces, individual layers, and posed states modular so later edits stay local. For a full character, settle the continuous head–neck–trunk proportions and attachment interfaces in one shared rest assembly, then verify each hair, garment, eye, and accessory part can be inspected and revised independently. An externally generated whole-character starting mesh is another option: evaluate its separability and actual openings before adopting it.
- At each stage, save the visible-edge wireframe, neutral shading, and current material from the same cameras. Prefer an inexpensive toon preview during iteration; reserve complex final shading and long motion renders for accepted geometry and materials. In Blender, the [capture helper](scripts/capture_checkpoint.py) renders this set from a baked snapshot ([usage notes](references/checkpoints.md#optional-blender-snapshot-helper)).

## 4. Iterate in testable rounds

- **Whole-form before fine detail**: Use the [whole-form visual review](references/checkpoints.md#4-whole-form-visual-review) to verify overall head proportions (cranium, cheek/jaw/neck, brow/eye recess, nose–lip–chin profile, ear placement) first, then the hairstyle made from flowing major fringe, side and rear pieces, with concealed backing only where necessary. A useful starting sketch is roughly a dozen to twenty expressive broad locks, not a fixed count; let their silhouette, spacing and overlap determine whether more are useful. Add fine locks, pigment and ink last.
- Compare candidate and baseline at identical registered cameras. Overlay reference outer contours and visible interior lines (eye rims, ear, lips, hair gaps) onto the actual mesh projection:
  - Distinguish **width error** (`dR - dL`) from **center shift** (`(dR + dL) / 2`) — a uniform shift usually indicates camera registration offset rather than shape error.
  - Score foreground/background mismatch on observable pixels only, and leave occluded or unknown regions out so hidden surfaces keep their shape.
  - Compare neutral clay geometry separately from toon shading, shadow ramps, and ink outlines, so 3D flaws stay visible.
- Use residuals across views to edit **one shared stationary 3D surface** so the same form reads naturally from each camera. [Q2/e4](../../researches/Q2/e4/experiment.ipynb) shows why true interior correspondences improve front-depth identifiability while extreme grazing uncertainty remains. After an important geometry or rig change, compare the same rest-pose overlay with the previous round; then inspect posed close-ups, such as a tilted head or bent limbs, to catch deformation issues outside the rest view.
- When editing high-detail geometry through a coarse cage, preserve fine residuals (e.g., via `base/neutral-study/cage-edit-propagation.mjs` or equivalent subdivision delta transfer) and recheck attachments and intersections.
- Store the actual exported relative morph arrays as they are. Summing endpoints and rounding the result can lose their original precision.
- When connectivity changes, create a new topology version and remap the rig and bindings onto it.

## 5. Assemble, articulate, shade, and export

- Seat eyeballs, eyelids, brows, and hair roots cleanly. For animated delivery, check the assembled rig early with a short real joint-motion sequence before expensive appearance work. Diagnose joint placement, weights, static form, and secondary dynamics separately.
- Allocate UV density by part and expected close-up. Prefer surface-attached masks and verified face-corner texture transfer to preserve approved geometry. See [component texturing and UV transfer](references/checkpoints.md#component-texturing-and-uv-transfer) and the [paired material diagnostics](references/checkpoints.md#6-lighting-animation-and-export-checks).
- Develop expressions on the approved neutral Basis, beginning with a complete blink and a real opening mouth. Test intermediate and combined poses (including lash/optical followers, head turns, and hair off/on) for attachment, light leaks, clipping, and reversed normals. Add independent clothing/hair motion after the underlying form and skeletal motion are stable.
- Keep neutral geometry, base color, contact shading, stylized face-shadow maps, rim lighting, and ink outlines independently toggleable so geometry errors stay easy to isolate.
- Test unseen intermediate angles and full rotation in both directions to catch popping, backface artifacts, or abrupt occlusion of the far eye.
- For delivery, once form and any required rig are approved, you can trim permanently covered faces on the delivery model. Keep the complete editable authoring geometry and wardrobe variants, and use coverage masks or switchable parts where visibility changes.
- **Export verification**: Reload the exported GLB in an independent standard viewer/loader (with custom project shaders off) to check transforms, axes, units, material slots, UVs, normals, skin weights, and animations.

## Shared repository operators & QA

Put reusable geometry, fitting, drawing, and rig operators in `base/`, and keep character-specific calibration, profiles, and inputs in `tasks/<role>/`. See the [operator map](references/checkpoints.md#map-the-operation-to-the-repository) before duplicating existing utilities.

Useful repo checks:
- Core unit & decoupling suite: `npm test`
- Shape-only topology/attribute preservation check:
  ```sh
  python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0
  ```
- Self-intersection / cross-part crossing check: `python base/qa/strict_crossing_gate.py model.glb --node "mesh name" --check`
- Quick two-image contour overlay (no manifest): `python base/qa/sheet_overlay.py sheet.png render.png out.png --box x0,y0,x1,y1`
- Registered multiview error board: `python base/qa/multiview_diagnostics.py manifest.json out_dir [--overwrite]`
