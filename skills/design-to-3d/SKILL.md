---
name: design-to-3d
description: Model, revise, or verify an editable 3D asset from concept art or multiview references. Use for characters, props and assemblies, turntable acquisition, semantic topology, layered hair and clothing, sculpting, wireframe and shaded checkpoints, deformation and GLB review.
---

# Design to usable 3D

Build an editable 3D asset that holds up across views. Animaker currently focuses on stylized anime heads and hair from concept art and AI-generated multiview references, though the workflow below also extends to props, bodies, and clothing.

**Tooling note:** This skill provides a concrete **template route** designed for general AI agents and non-expert 3D workflows (defaulting to static multiview AI images + CPU scripts, with optional 360° video or GPU priors). The repository includes Python, Three.js, and optional Blender helpers, but you are free to adapt these stages to any modeling engine or toolchain (Blender, Python/trimesh/Open3D, Three.js, Houdini, etc.) as long as the geometric checks and export quality hold.

For a revision, keep verified work and restart at the earliest failing stage. See [prompt templates](references/prompt-templates.md), [stage checklists](references/checkpoints.md), [topology and deformation](references/topology-and-deformation.md), [source-camera calibration](references/rigid-source-calibration.md), the [research protocol](references/inverse-modeling-research.md), and the [field notes from a nine-revision build](references/iteration-field-notes.md) for working with a non-expert. The timecoded [Cube to Sorin study](references/cube-to-sorin.md) is a useful reference for choosing a construction order.

## 1. Turn the design into usable references

- Identify proportions, style, moving parts, and distinctive features from one or two design images. Note which details are clearly visible, inferred, or conflicting across drawings.
- Generate matched multiview keyframes with consistent rest pose, lens/projection, framing, scale, and neutral lighting: front, ±45°, both profiles (±90°), both rear three-quarters (±135°), and back (at least 8 distinct orientations), plus close-ups of occluded parts (ears, eye sockets, hair layering). For heads, a neutral bald pass and a styled-hair pass are usually easiest to fit separately.
- Optional: condition a slow, single-direction 360° turnaround video on the keyframes, or generate normal/depth guidance passes (note that normal maps add surface orientation cues rather than replacing missing viewpoints).
- **Common pitfalls to catch early**: AI multiview sheets and videos frequently mirror or repeat one side (e.g., 315° duplicating 45°), reverse rotation direction, drift in focal length/head scale, or hallucinate rear skull thickness on an open shell. Use nose direction, ear identity, and asymmetric bangs/accessories to detect flips and duplicate panels before fitting. For a quick first test, run `python base/qa/opposite_views.py SHEET.png --a x0,y0,x1,y1 --b x0,y0,x1,y1` on each pair of panels 180° apart.

## 2. Register cameras and separate evaluation views

- Establish explicit conventions upfront: units, handedness, forward/up axes, rest transform, and projection (orthographic vs. perspective).
- Estimate shared scale, origin, and camera angles from stable visible features across views. Keep pixel aspect ratio and relative feature proportions fixed, and compare baseline vs. candidate under identical camera registration so shape changes stay distinct from camera shifts.
- Before fitting, set aside whole contiguous angle ranges with guard bands on either side. These reserved views give an honest check of how well the shared shape generalizes. Previously inspected angles remain useful as regression checks.

## 3. Author an editable semantic base

- Choose target complexity from the quality–cost frontier, distinguishing authoring polygons (quads/control cages) from exported triangles. See [triangle complexity and density](references/checkpoints.md#3-triangle-complexity-and-density) for how to count them.
- Plan semantic edge flow before detailing: physical openings (eye sockets, mouth), feature boundaries (brow, nose bridge, jaw, ear attachment), and deformation loops. Place poles away from eyelid folds, mouth corners, and critical silhouettes.
- For characters, build and verify the **bare head** before adding major hair masses. Inspect the actual wireframe, cross-sections, and a coarse turnaround before subdividing. See [topology and deformation](references/topology-and-deformation.md) for socket cutting, ocular depth, and layered hair construction.
- Keep coarse cages, refined surfaces, individual layers, and posed states modular so later edits stay local.
- At each stage, save the visible-edge wireframe, neutral shading, and current material from the same cameras. In Blender, the [capture helper](scripts/capture_checkpoint.py) renders this set from a baked snapshot ([usage notes](references/checkpoints.md#optional-blender-snapshot-helper)).

## 4. Iterate in testable rounds

- **Whole-form before fine detail**: Use the [whole-form visual review](references/checkpoints.md#4-whole-form-visual-review) to verify overall head proportions (cranium, cheek/jaw/neck, brow/eye recess, nose–lip–chin profile, ear placement) first, then major hair silhouette and layering (cap -> underlayer -> outer fringe/side/rear masses), and add small locks, pigment, and ink last.
- Compare candidate and baseline at identical registered cameras. Overlay reference outer contours and visible interior lines (eye rims, ear, lips, hair gaps) onto the actual mesh projection:
  - Distinguish **width error** (`dR - dL`) from **center shift** (`(dR + dL) / 2`) — a uniform shift usually indicates camera registration offset rather than shape error.
  - Score foreground/background mismatch on observable pixels only, and leave occluded or unknown regions out so hidden surfaces keep their shape.
  - Compare neutral clay geometry separately from toon shading, shadow ramps, and ink outlines, so 3D flaws stay visible.
- Re-score the rest pose after every round, including animation-only changes, and compare with the previous round's numbers. Then inspect posed close-ups (head tilt and turn, raised arms, crouch), since neck joins and profile mouths can fail there while the rest-pose contours match.
- Use residuals across views to edit **one shared stationary 3D surface** rather than per-view hacks.
- When editing high-detail geometry through a coarse cage, preserve fine residuals (e.g., via `base/neutral-study/cage-edit-propagation.mjs` or equivalent subdivision delta transfer) and recheck attachments and intersections.
- Store the actual exported relative morph arrays as they are. Summing endpoints and rounding the result can lose their original precision.
- When connectivity changes, create a new topology version and remap the rig and bindings onto it.

## 5. Assemble, articulate, shade, and export

- Seat eyeballs, eyelids, brows, and hair roots cleanly. Test rest, half-blink, full-blink, jaw open, and key expressions/head turns for light leaks, clipping, and reversed normals.
- Keep neutral geometry, base color, contact shading, stylized face-shadow maps, rim lighting, and ink outlines independently toggleable so geometry errors stay easy to isolate.
- Test unseen intermediate angles and full rotation in both directions to catch popping, backface artifacts, or abrupt occlusion of the far eye.
- For delivery, once form and rig are approved, you can trim permanently covered faces on the delivery model. Keep the complete editable authoring geometry and wardrobe variants, and use coverage masks or switchable parts where visibility changes.
- **Export verification**: Reload the exported GLB in an independent standard viewer/loader (with custom project shaders off) to check transforms, axes, units, material slots, UVs, normals, skin weights, and animations.

## Shared repository operators & QA

Put reusable geometry, fitting, drawing, and rig operators in `base/`, and keep character-specific calibration, profiles, and inputs in `scratch/<role>/`. See the [operator map](references/checkpoints.md#map-the-operation-to-the-repository) before duplicating existing utilities.

Useful repo checks:
- Core unit & decoupling suite: `npm test`
- Shape-only topology/attribute preservation check:
  ```sh
  python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0
  ```
- Self-intersection / cross-part crossing check: `python base/qa/strict_crossing_gate.py model.glb --node "mesh name" --check`
- Quick two-image contour overlay (no manifest): `python base/qa/sheet_overlay.py sheet.png render.png out.png --box x0,y0,x1,y1`
- Registered multiview error board: `python base/qa/multiview_diagnostics.py manifest.json out_dir [--overwrite]`
