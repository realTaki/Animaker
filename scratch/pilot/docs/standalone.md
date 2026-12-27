# Standalone character & face study

With Node 20+ and npm:

    npm ci
    npm test
    npm run build

Open **dist/index.html** for the accepted physical Pilot in an ordinary glTF loader; optional `npm run export` builds only the asset. See [the current entry and verification](../README.md). The remainder of this note covers the project anime viewer and its older diagnostic stages.

Open **dist/anime-pilot.html** by double-clicking it in a WebGL2 browser. No server, Clay install, or network connection is needed to **run** the built viewer. Use **Original / Anime correction** at a fixed angle: eye placement and the visible lower-face contour change with the character’s view angle. **Bare sculpt** hides the hair, eye/mouth drawings and ink, uses normals recomputed from the shared mesh, and applies the same studio light. Drag freely, pick a camera angle, or select **Full body** and an animation. In the historical drawing mode, the eye curves use the skinned surface, not a billboard. The current character instead has physical eye and eyelid geometry.

## Where the change lives

- `scratch/pilot/model/head.ts` and `scratch/pilot/model/hair.ts` create the actual neutral skin, pinnae and connected fringe locks. The reference character's source measurements and drawing style are in `scratch/pilot/profile/`.
- `base/drawing/{face-projection,view-eye,turn-lattice,ink-strokes,strand-guide}.ts` provides the reusable head-relative corrections. Each character supplies anchors, units, curves, materials and handles. Fill and outline see the same underlying surface. Eyes are painted on the head and disappear behind physical skin or hair; no far-eye billboard or per-camera painting is composited over the render.
- `scratch/pilot/drawing/{face,toon}.ts` binds those primitives to this Pilot. It composes the jaw, orbital mask, temporal locks, ears and measured eye/nose/brow drawing. [Measure a different character](turnaround-fitting.md) describes extracting a profile, running a fit and comparing actual held-out views.
- `scratch/pilot/tools/web/build.mjs` resolves the original Clay modules to `scratch/pilot/preview/compat.ts` for this character, with the portable modelling subset in `base/web/modeling.ts`. The shared library does not import the reference character. `npm test` checks that resolved graph.
- The historical `dist/legacy/anime-pilot.glb` contains geometry, skin and animation with **neutral vertex-colour materials**. Standard GLB doesn't carry this app's live procedural eye drawings, directional strands, ink, or secondary-motion solver. The standalone HTML is the interactive, view-dependent result.

## Fidelity & validation

The web port implements the CAD subset this pilot needs using Three geometry and mesh CSG. Rounded polygon corners, profile offsets and some sweeps are approximations. Native edge finishing (chamfer, fillet and softening) is not reproduced. It is a character viewer, not a reimplementation of Clay's world. The viewer runs in the browser; it doesn't send models or camera input anywhere. Credits and the bundled libraries' license notices are in the HTML.

The geometry test bakes the full character, validates attribute/index ranges and clips, verifies the original topology and joint bindings. `scratch/pilot/tools/web/capture.py` optionally renders both variants at 0, ±30, ±45, ±60 and ±90 degrees with Playwright in an installed Chromium. The untextured views recompute surface normals rather than using the authored anime normals; they are identical across modes. Inspect the eyes at oblique angles and both sides, and check that the front and profile views stay unchanged.


## Calibrate a new face

The front, side and three-quarter drawing are all needed. Use the model's actual camera silhouette, not its triangle count, to choose the shape. A drawing may not be calibrated to a precise yaw; the pilot's drawn three-quarter appears closer to 30° than 45° from eye spacing. Start by aligning one eye and head height with a **similarity** transform (uniform scale, eye-line roll, translation). Do not stretch the reference until it fits. Trace visible borders only. Treat skin/hair occlusions as such and do not invent a hidden cheek.

An editable annotation for the supplied pilot reference is `scratch/pilot/tools/web/pilot-calibration.json`. Once `scratch/pilot/tools/web/capture.py` has produced the fixed-pose WebGL views:

    python scratch/pilot/tools/web/overlay.py --calibration scratch/pilot/tools/web/pilot-calibration.json --before dist/renders/ink-classic-30.png --after dist/renders/ink-refined-30.png --yaw 30 --output dist/pilot-trace-30.png

The overlay tool needs Pillow and NumPy. Its reference tracing is hand annotated; its red render border uses a palette-specific skin mask. The comparison is a diagnostic, not measured proof of exact drawing pose. The 45° comparison is intentionally labelled angle-uncertain. Reuse the tool with your own image, crop, preset-landmark JSON and skin detector for a new character. Adjust one profile family at a time, inspect the clean picture and trace, and recheck 0°, ±30°, ±45°, ±52°, ±56°, ±60°, ±75°, ±90° and intermediate rotation. View-dependent corrections live only in the viewer. Both GLB export paths retain the neutral rest shape.

## Calibrating intermediate views in the browser

The two optional controls below are independent. Neither runs by default.
Both use yaw measured in the head frame. The orbit target and the head joint
can differ, so nominal camera angles may differ slightly from head angles.
Use a neutral key before profile when endpoint images must remain unchanged.

* `pilotStudy.setTurnGuide(keys, frontalEyeWidthMm)` adds near and far eye
  controls after the character's existing projection. Each key has `degrees`
  between 0 and 90 in increasing order and optional `near` and `far` drawings.
  Use `width`, `height` as positive ratios and `x`, `y` as fractions of one
  frontal eye width. Positive X moves toward that eye's temple. Omitted fields
  equal identity at that key. The shape-preserving cubic in
  `base/drawing/turn-guide.ts` interpolates each field independently. It moves
  the lash, iris and blinking lid as a unit. The original visibility test
  still decides when the far eye disappears.
* `pilotStudy.setContourGuide(spec)` compiles paired, mirrored vertex offsets
  from a handful of elliptical regions in the face drawing. In
  `base/drawing/face-shape.ts`, each pin has `at: [x,y]`, `radius: [rx,ry]`,
  `across` and `lift`, all in millimetres. Positive x and across point toward
  the visible ear. The UVs must be the original drawing coordinates, the
  mesh in metres with +Z forward, and the head aligned with the mesh at rest.
  `frontDepth` gives the two Z values where front weighting begins and
  reaches one. `window` gives the start, full, hold and end angles. Both
  fill and outline use the same geometry. The cache assumes fixed rest
  positions. Recreate it after editing the neutral head. Offsets add where
  pins overlap. Check for folds, especially at the jaw and nose.

A synthetic smoke test for the supplied viewer, independent of the art presets:

```js
pilotStudy.setTurnGuide([
  { degrees: 35, near: { width: 1.1 }, far: { x: -0.08 } },
  { degrees: 80 }
], 30);
pilotStudy.setContourGuide({
  window: [10, 40, 50, 80], frontDepth: [0, 25],
  pins: [{ at: [0, 1410], radius: [32, 32], across: 6, lift: 2 }]
});
```

Orbit in **Anime correction** mode. Compare both directions at a fixed
angle. Restore with `pilotStudy.setTurnGuide([], 30)` and
`pilotStudy.setContourGuide(null)`. The controls leave **Original** and
**Bare sculpt** alone. The browser test covers reset, both turning directions,
endpoints and returning to the same pose from different directions.

## Interoperable neutral GLB

The historical `npm run export:legacy:portable` writes `dist/legacy/anime-pilot-portable.glb`.
The raw predecessor `npm run export:legacy:raw` path preserves packed shader data in
vertex colours, including values outside the standard colour range. It can
trigger validation errors in strict glTF readers. The portable export stores
the original data in the custom `_DRAWING` attribute, emits opaque colours
with a pilot-specific hair tint, merges repeated joint influences and
normalizes them. Only direct skinned children of this bake's unanimated
identity group are lifted to scene roots. The exporter consumes a fresh bake.
Other characters must supply their own tints for packed attributes.

Both versions omit runtime ink, procedural eyes and secondary motion. Inspect
the HTML for appearance. For interchange, check the portable file with the
[Khronos validator](https://github.com/KhronosGroup/glTF-Validator) and
reload the animations in the target application. Unused TEXCOORD_0 notices
are expected for the untextured fallback materials.

## Stationary optics vs. view-directed art
The viewer's geometry selector exposes three *alternatives*, not three layers
to stack. **Directed drawing** uses the measured per-yaw skin/strand and eye
brush. **Fixed neutral drawing** freezes all authoring coordinates, including
the far-pinna tuck. **Fixed 3D globes and lids** instead rounds the physical
orbital plane and seats a closed, embedded pair of ocular surfaces and raised
contoured lashes in it. These rigid features have no camera input. The
eyebrows, nose accent and connected lip line are stationary surface strokes;
the independent pigment plane reads from true object coordinates. Camera
projection, depth testing, lighting and antialiasing still work normally.

Core: `base/model/{orbital,fixed-eye,rigid-part,surface-stroke,triangle-surface}.ts`. Character:
`scratch/pilot/profile/pilot-fixed-orbit.json`, the front stations in the
Pilot lid/ink profiles, and `scratch/pilot/model/fixed-optics.ts`.
The physical profile pins both eyelid corners in front and side projection;
it does not require optically inconsistent drawings to agree exactly. Both
rest scalp volume and physical ear placement are shared between studies.
Static and directed results are not claimed to be identical.

`npm run export:legacy:fixed` writes a third, separate neutral GLB. The fixed rig
includes true scleral geometry, standard materials with vertex-sampled iris
pigment, upper lash, and face strokes bound to the same physical head joint.
Some real-time toon/hair shading remains a viewer feature. The physical entrance has its own rigid iris and real eyelid morphs. The viewer forwards blink amount (not camera yaw) to these meshes. The directed drawing’s expression pens remain a separate study.

Capture a three-way comparison or an independent reverse-angle sweep:

```sh
CHROMIUM_PATH=/path/to/chromium python tools/turnaround/fixed_study.py \
  dist/anime-pilot.html output/eyes --angles=0,40,64,90,105,120,145,180,-90,-40
```

Every PNG is rendered at the same physical angle and lens. Capture either
groom independently; `bare` disables the back-of-ear undercoat and baked
fringe shadow as well as the main hair mesh. `--head` rotates the bone under
a stationary camera; `--pitch` changes physical elevation. Matched video
frames are selected by pose, not by linear interpolation over clip length.

Fixed optics optionally accept independent blink pose (0–1); movable physical lids and tapered lashes carry three mesh blend shapes in the portable glTF. Run `npm run verify:legacy:fixed` after `npm run export:legacy:fixed` to load the binary in the independent standard Three.js GLTFLoader and verify parts, real orbital spacing under head-bone rotation, standard materials, clips and blink keys.

Ordinary glTF runtimes can drive the three mesh morph weights in order as `max(0, 1 - abs(3*q-k))`, for `k=1,2,3` and blink amount `q` (0=open, 1=closed). These keys are controls, not an additional baked animation: all 29 existing motion clips remain present.
