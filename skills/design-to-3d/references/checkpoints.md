# Modeling checklists and diagnostic stages

Use the stages relevant to your current task. During rapid exploration, lightweight visual and metric checks are enough; for milestone reviews or benchmark comparisons, run the full checklist below. Any modeling tool or script stack can be used—the Blender and Three.js helpers below are optional templates.

## 1. Setup and reference hygiene

- Record basic run metadata: reference files used, camera/projection convention, units/axes, pose state, and command/seed so good rounds can be reproduced.
- Keep raw reference inputs separate from derived masks, fits, and renders.
- Register views with a shared scale and crop before comparing candidates. Reserve held-out angle ranges before fitting, keeping mirrored duplicates together in the same split.
- When every observation of a feature was needed to model it, report that the feature has no independent view coverage and aim to add a fresh angle.
- Set feature tolerances before editing, based on annotation repeatability, registration uncertainty, and intended screen size. Define the target gap or thickness range for each interface, along with any intentional contacts.
- Mark occluded, cropped, or uncertain regions as unknown rather than treating them as empty background.

## 2. Stage snapshots (recommended milestones)

At each stage, save the visible-edge wireframe, neutral shading, and current material pass from the same cameras.

| Stage | Character focus | Prop / assembly focus | Useful artifacts to inspect |
|---|---|---|---|
| **Block** | Bare head proportions | Major volumes & contact plane | Front/side/3/4 silhouettes, width/depth sections |
| **Semantic cage** | Eye sockets, mouth, ear, jaw loops | Openings, walls, seams, hinges | Visible-edge wireframe, boundary loops, section cuts |
| **Refined form** | Sculpted skin with optical parts toggled | Bevels, shell, insets | Coarse vs. evaluated mesh, signed overlays |
| **Layers** | Flow plan -> main fringe/side/rear pieces -> concealed backing if needed | Interior -> cover -> hardware | Isolated & cumulative views, layer order, clearance |
| **Appearance & motion** | Blink, jaw, expressions, head turn | Moving part sweep | Neutral clay vs. material vs. ink; light sweep & turnaround |
| **Delivery** | Reloaded GLB rig & expressions | Reloaded assembly & pivots | Independent standard viewer check, triangle count, crossing check |

### Optional Blender snapshot helper

If you are authoring in Blender 4.3+ (Cycles + Freestyle), [capture_checkpoint.py](../scripts/capture_checkpoint.py) captures `shaded.png`, `neutral.png` (clay), `wire.png` (visible mesh edges on clay), and `capture.json` (camera/projection matrices and mesh counts) from a baked `.blend` copy:

```sh
blender -b --factory-startup --disable-autoexec "$SNAPSHOT" --python-exit-code 1 \
  --python skills/design-to-3d/scripts/capture_checkpoint.py -- "$OUT"
```

Bake modifiers/pose on a disposable copy first (disable subdivision for the cage pass) and verify `camera_world_rows` and `projection_rows` in `capture.json` match across rounds. Write each capture to a fresh output directory, or pass `--overwrite` to clear and replace an existing one.

**Smoke test**: Give the default Blender cube a colored material, camera, and light. In Edit Mode, select all and subdivide with two cuts, then save a temporary snapshot and run the command above. Expect 56 vertices, 108 edges, and 54 quad faces, with gray clay and a 3 × 3 grid on each visible side. Changing the lens on a second snapshot should change the projection matrix. The helper stops on a live subdivision modifier, or on a reused output path unless `--overwrite` is given.

## 3. Triangle complexity and density

- Distinguish **authoring polygons** (quads/control meshes) from **exported indexed triangles** (including optical layers, hair, and outline shells).
- Count triangles from an independently reloaded GLB. Include optical surfaces, ink/outline shells, and any hidden geometry, and break the total down by head/features, hair, body, clothing, and accessories.
- Check coarse whole-form shape before increasing subdivision density; add loops locally where shape or deformation needs support rather than globally over-subdividing.
- Working engineering guide for full characters: ~10–20k initial faces, refining for quality as needed, then optimizing toward <=60k when quality is preserved. Choose head/hair density from the measured quality–complexity frontier.

## 4. Whole-form visual review

- Review the **bare head** first (cranium/forehead, cheeks/jaw/neck, brow/eye recess, nose–lip–chin profile, ear attachment), then **major flowing hair pieces** (part/crown, broad fringe, side and rear silhouettes, overlaps, scalp coverage), before fine locks, pigment, and ink.
- Show reference above render plus a clean contour/interior-feature overlay (e.g., red = source only, cyan = model only, white = overlap) at normal view size and enlarged crops of the worst regions.
- For hair, review several independently editable broad pieces first: root/mid/tip sections, thin crescent or leaf profile, smooth cubic/centripetal guide, transport and real overlap. Choose a concealed liner only for genuine coverage gaps. A fixed-light clay turntable, contour overlays and separate textured/toon turntable make both flow and shading easy to assess. To diagnose wrinkles, compare curve parameterization, section frame continuity, and actual foldovers against shader/ink strokes.

## 5. Measuring visible differences

Use [base/qa/multiview_diagnostics.py](../../../base/qa/multiview_diagnostics.py) (or an equivalent overlay script) for registered multi-view error boards:

1. **Separate registration from shape**: On a horizontal section (`+x` right), with left/right edge errors `dL` and `dR` (model minus reference), **width error** is `dR - dL` and **center shift** is `(dR + dL) / 2`. Uniform shifts across unrelated parts point to camera registration drift rather than sculpting error.
2. **Signed contour & interior metrics**: Project outer silhouettes and visible interior lines (eye rims, lips, ear, hair gaps), measure signed error along the reference normal (median, P95, worst sample), and check reverse distance to catch spurious protruding geometry.
3. **Unknown regions**: Score only observable pixels; display occluded/cropped regions in gray.
4. **Focus edits**: Prioritize the 1–2 largest whole-form errors per round rather than chasing tiny pixel metrics while major proportions are off.

## 6. Lighting, animation, and export checks

- **Lighting controls**: Keep neutral clay, base color, contact shading, stylized face-shadow map, rim/specular, and ink outlines independently switchable. Sweep the key light around a fixed head/camera, then orbit the camera with head and light fixed to verify that shadows stay attached and shading reads consistently.
- **Face-shadow map**: One implementation authors a scalar threshold field in face UVs. Express the surface-to-light vector in the head frame, use the signed horizontal angle to pick a side, and compare its normalized magnitude to the threshold with a narrow smooth transition. Handle overhead light and the center crossing explicitly, and author both sides for asymmetric faces.
- **Rigging & expressions**: Check inverse bind matrices, joint names and order, valid indices, and finite nonnegative skin weights that sum to 1 within the declared encoding precision. Then check rest placement and key motions (neutral, mid-blink, full blink, reopening, jaw open, smile, head turn) from front, side, and rear angles.
- **Export verification**: Reload the exported GLB in an independent standard loader (with custom runtime shaders off) to verify axes, units, material slots, UVs, normals, culling side, morphs, and animations.
  - For shape-only edits that should preserve topology/attributes: `python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0`
  - For self-intersection and posed cross-part checks: see [base/qa/triangle-crossings.md](../../../base/qa/triangle-crossings.md).

## Map the operation to the repository

Reusable operators live in `base/`; character profiles and inputs stay in `scratch/<role>/`. Paths below are relative to `base/`.

| Operation | Existing starting point | Role / caller responsibility |
|---|---|---|
| Explicit cage | `neutral-study/subdivide-quad.mjs` (Catmull–Clark), `neutral-study/indexed-surface.mjs` | Author semantic faces/boundaries, remap attributes after topology changes |
| Fitting & seating | `fit/head_cage.py`, `model/head-cage.ts`, `neutral-study/projected-anchor.mjs` | Supply calibration, scale, layer filter, and anchors; rebuild sampler after edits. Isolate the intended surface for `projected-anchor`, since outer hits may land on another one, and treat a miss as unknown |
| Eyes & ears | `model/orbital.ts`, `model/fixed-eye.ts`, `model/auricle.ts` | Supply orbital measurements, opening loops, eyelid travel, ear root, pigments. `fixed-eye` `carve` moves positions on a clone; use a topology edit to remove spanning faces |
| Hair locks | `neutral-study/swept-ribbon.mjs`, `neutral-study/traced-lock.mjs`, `fit/mask_row_inverse.py` | Supply Bézier or traced rails, width/thickness profiles, layer order, stable transport, tip treatment and clearance; use a true single apex for pointed locks |
| Volumes & rig | `model/body.ts`, `model/hand.ts`, `rig/humanoid.ts`, `model/weights.ts`, `motion/springs.ts` | Supply profiles, joint positions, rest pose, limits, and spring parameters |
| Cloth & hardware | `garments/pattern.ts`, `model/seams.ts`, `model/rigid-part.ts` | Supply patterns, ease, hems, attachments, and collision checks |
| Finish | `drawing/toon-program.ts`, `model/contact-shade.ts`, `drawing/ribbon-atlas.ts` | Supply palettes, face-shadow map, masks, UVs, and standard-GLB fallback check |
