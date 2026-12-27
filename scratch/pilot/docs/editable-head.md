# Editable character head: one cage, two useful outputs

The pilot branch keeps the already-tested fixed head for comparison. To inspect the **editable quad candidate** in the actual character, run `npm run build`, open `dist/anime-pilot.html?cage=1` and select the fixed three-dimensional eyes. Removing the URL option returns to the old study. No Clay, network service, image stack or eye-facing-camera effect is needed. To inspect independent engine output:

1. `npm run export:fixed` generates the existing character rig, body, hair and optical parts.
2. `npm run export:cage` builds the subdivided head and embeds fixed lens pigments in `dist/anime-pilot-quad.glb`. Open this directly with a standard glTF loader. The reference game shader isn't required; a normal PBR renderer will shade it differently.
3. `node scratch/pilot/tools/retopology/build.mjs --levels=0` exports the editable control surface to the same output path. Preserve the two products under distinct names if you want both. `--levels=1` makes the one-step Catmull–Clark result; `--levels=2` is available for offline inspection.

## What is real geometry?

The Pilot authoring record is `scratch/pilot/profile/pilot-neutral-quads.json`: 2,240 editable rest vertices, 2,238 quads, in metres. The orbital openings and walls, perioral opening and lining, nasal tip, cranial vault and two rooted auricles share one continuous mesh. Forty-seven named chart rings survive subdivision. The eye globes/lids and brow/nose ink are separate mounted parts; the eyes must remain removable for diagnostics. The body and hair currently keep their working construction, not a whole-character retopology. The GLB has ordinary joint weights, eye blink targets, a lip-part target and body animation clips; it is not a complete talking-face system.

Edit character controls, not evaluator code. Keep the vertex index and ordered rings when substituting a compatible shape. `controlLandmarkLoops` refers to coarse controls; `realMeshEdgeLoops` refers to actual adjacent edges of the exported mesh. Every subdivision inserts the true edge-point ID between each original pair. The original control ID *labels* survive, but control vertex positions and their evaluated limit positions are not identical. `scratch/pilot/adapters/model/editable-cage.ts` and `subdivision-patch.ts` are independent of these role dimensions. The 2,240-point input is not created anew from a high-resolution level set when a designer changes it. For this pilot conversion, the historical surface is still a witness for skin colour/weight transfer; the native ear chart and iris pigment do not copy old-ear or per-angle images.

## Fitting a role and checking it

Use a full-turn video where possible. With only pictures, use at least eight distinct angles and treat unobserved regions as uncertain. Separate bare-head, full-hair head and clothed-body stages. Register one shared rest pose, camera and scale from dependable landmarks; estimate nonuniform yaw, reject cuts and do not change cameras between shape comparisons. Fit coarse control regions using the training angles, then compare the evaluated Catmull–Clark surface, not merely its control polygon, against that target. Preserve unrelated features and their semantic indices during local grafts. Pin the asset before independent checks. For this character the initial subdivision shrank the vault even when the polygon shape seemed correct; fitting the fixed subdivision operator restored the measured outside contour without warping pictures or changing test cameras.

Render positive and negative yaw, rear obliques and turned-head poses, plus closed/half/open eyelids and mouth. Compare source above / actual asset below and overlay full and internal feature contours. Keep shader/camera ablations separate from geometry. A watertight mesh may still intersect itself: for each edited feature, test the **coarse and subdivided physical surfaces** for reversed normals and strict nonadjacent triangle crossings. Strict tests ignore coplanar/tangent contacts and are not a blanket guarantee of full-character clearance. Local patch acceptance is separate from likeness. Raw videos, reference frames and fitted camera manifests are not included in this repository.

The one project workflow is [design-to-3d](../../../skills/design-to-3d/SKILL.md). Pilot's historically useful notes about its existing construction remain [role design notes](design/upstream-notes), not a second active skill. For the editable candidate, the slight `Lips_part` pose is intentionally bounded in the exported shape key, not the viewer slider. The uncapped experimental maximum caused lip-wall crossings. Use `python -m base.qa.strict_crossing_gate <asset.glb> --node Face --loop 'Auricle.*' --check` to check a real exported neutral head. For nape light studies, the NPR comparison samples one fitted material field in rest space across both head and torso. This calibrated light-study is not baked as a photographed shadow into the ordinary PBR asset.

### Edit the real quads in Blender or another DCC

The game GLB is triangulated, as glTF requires. For direct vertex editing use the original quads instead:

```sh
python -m base.fit.cage_io export scratch/pilot/profile/pilot-neutral-quads.json dist/pilot-control.obj
# In the DCC, keep the metre coordinate system and vertex/face order.
python -m base.fit.cage_io import scratch/pilot/profile/pilot-neutral-quads.json dist/pilot-control-edited.obj --out dist/pilot-edited.json
```

After review, replace the role profile with the edited JSON and rebuild. The importer rejects a changed index layout; new cuts/loops require an explicit semantic rebind instead of silently breaking eyelids or morph targets. Use the renderer again to check the actual limit surface and both open/closed expressions.


### Separate neck shape, shadow and clothing

When a neck appears too short, inspect the same camera with (1) the fitted rest-space pigmentation enabled, (2) that pigmentation disabled with the real face lighting retained, and (3) a neutral surface shader. Check the outer skin-to-clothing boundary and the internal shadow-to-lit-skin boundary separately. For the Pilot the rear shadow transition was already within one pixel of the source on a 200-pixel crown-to-chin scale. The physically visible skin ended **nine** pixels too high. Repainting that boundary would therefore have been the wrong operation.

Changing only the character's posterior collar drop by 0, 10 and 14 mm moved the visible rear skin edge from image row 199 to 205 to 209 (source: 208); the rear dark boundary stayed at row 182 (source: 181). Both rear obliques ended at row 211 rather than 201 (source: 212). This was a physical collar, edge and skin-cut adjustment with the front neckline retained; it does not fix all lateral neckline differences. These numbers describe this registered asset and camera, not another character's target proportions. `scratch/pilot/profile/pilot-neckline.json` controls the cut. The private sources and registered plates stay outside Git.

The nape calibration script consumes the original training pose table, a fixed registration, real source frames and geometry-position passes. Its weighted fit balances poses and bakes a continuous field sampled per fragment at rest XYZ; it does not relight or alter the portable PBR material. Ear pigment likewise uses its own rest chart transported by exactly the same subdivision weights as the edited ear. A narrow shape in front view may belong to the ear surface orientation rather than the occluding hair or scalp: compare head-on and isolated ears before editing.

### Check between the optical poses, not just at their keys

The Pilot upper-lash brush is a simple rest-space polygon, not a camera
decal. Reject self-intersections (including a vertex touching an unrelated
edge) before triangulating it. The upper cover can have an authored, local
temporal rest offset while the central iris remains open. Apply that rest,
the fixed seated cornea, and the three blink keys in the same coordinates.
The ordinary GLB plays those shapes by linear interpolation.

A pair of keyframes individually clear of the cornea need not have a
collision-free interpolation. Sample each physical moving triangle's
interior, edges and vertices over each interval; apply bounded lift only to
the implicated vertices on the two surrounding keys. Reject a new look if
the exported geometry still cuts through the eye, or if clearing it spoils
an actual pose. Pilot's stationary iris supports small, layered pupil colour,
independent of its lid poses and camera.

On the seated character, an early candidate had 34 and 32 upper-lid/corneal
triangle intersections per eye at 1/12 and 1/6 blink. The revised surface
tested at 18 poses on both sides with no strict crossing of upper or lower
cover against the globe. A separate ordinary GLB viewer found 0/1/0/0/0
visible eyeball-mask pixels at full closure in front, +40, +90, −40, −90
degrees. At rest, ±120 still show a narrow edge (18/19 ID pixels at this
test resolution); this is not exact source matching. These tests neither
prove continuous-time nonintersection nor replace a shaded visual review.

### Check the lash against the moving eyelid too

A clean eyelid/globe test does not prove the lash lies on the cover. On the
previous Pilot, the drawn upper lash intersected the lid in **54 triangle
pairs per eye at rest, and 217 at one-sixth blink**. Testing only existing
brush vertices missed crossings through triangle interiors. The correction
is offline on the real mesh: clip pairs of local chart triangles in two
dimensions, evaluate their relative depths at every corner of the overlap,
and seat the affected paint vertices above the eyelid. Identical brush seam
vertices share their correction. Sample both moving surfaces under the same
linear morph interpolation as a glTF client and constrain both adjacent
keys. Put the depth axis and displacement limit in the asset's local
coordinate convention. Reject corrections that would detach the pen.

`scratch/pilot/adapters/model/projected-clearance.ts` handles static or matching absolute
morph tracks. It does not retarget different animations, linearly
interpolate camera corrections, promise continuous collision freedom or
replace a standard loader review. The Pilot profile opts in. To check the
actual portable asset and both sides with the shared triangle-intersection
test, run:

```sh
python tools/qa/check-optic-contact.py dist/anime-pilot-quad.glb --ink --check \
  --poses 0,.041667,.083333,.125,.166667,.208333,.25,.291667,.333333,.375,.416667,.5,.583333,.666667,.75,.833333,.916667,1
```

At these 18 poses, the tested Pilot asset had zero strict crossings for
both lids against the globe, and for the upper lash against either the upper
lid or the globe. An independent normal glTF render showed a connected
upper line and retained covered eyes during closure; a very thin rear-oblique
eye edge remains visible. This is a local physical/drawing fix rather than
a claim that all views match the reference.
