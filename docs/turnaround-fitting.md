# Draw a character in the round

This Three.js path does not require Clay. It produces a rigged neutral mesh plus a head-relative drawing rig for eyes, fringe, cheeks, and lip ink. A static GLB can carry the neutral geometry and bones; it does **not** automatically reproduce this runtime look in arbitrary viewers.

## From guide to character

1. Start with a character sheet that artists approve, not automatically with the frontal frame of an animation. Generate or draw a turn strip from the same design, neutral expression, consistent lighting and focal length. Keep the original image and camera metadata privately if the reference is not yours to redistribute. Inconsistent drawings do not define a unique 3D face.
2. Trace the outside of visible skin and hair, chin, root/corners/top/bottom of both visible eyes, the iris, nose, mouth, forehead openings and visible ear. Use masks only as suggestions: dark bangs and eyelashes can merge, pale highlights can masquerade as the sclera, and the nose can switch from an interior mark to a true silhouette. Unobserved landmarks are absent, not zero. `reference/pilot/profile/pilot-observed.json` contains only numerical observations. No source pixels are sampled by the renderer. For an open neutral eye the mask of bright pigment gives a **lower bound** on the upper lid. The compiler takes the concave upper/convex lower envelope and regularizes it toward a single smooth arch, so a dark pupil cannot carve a notch. A deliberately stylized folded lid can opt out with `convexLids: false`.
3. Calibrate against an orthographic camera. Specify the head joint's pixel position, millimetres per pixel, and matching camera poses; compare drawings after **one uniform crown–chin scale and cranial translation**, not separate eye/face stretches. Estimated yaw from three sparse landmarks is a proxy, not a recovered physical camera. For Pilot the source labels are 0/30/45/52/56/60/75/90°; the paired cameras are 0/23/40/43/50/64/82/90°. The 52° and 75° drawings are withheld from fitting; their poses are estimated separately. Also inspect nominal, mirrored, pitched and intermediate fixed-camera shots. Publish both labels whenever they differ.
4. Build the **neutral mesh first**: jaw width changes continuously with height, side hair is a tapered section, outer fringe tips extend their actual crown-to-tip surfaces. Solve only differences for which static geometry is not enough. The two bounded, regularized residual grids are separate for groom and flesh. They move actual rigged surface vertices and their corresponding ink hulls. No floating image card or transparency trick is substituted for a missing eye. The eye rig interpolates curves across view: upper/lower lids enclose pigment and catchlights sampled on the visible head surface. A single connected lip stroke follows the face and can smile. The brow, mood, pigment and lighting style remain authored.
5. Render first; verify top/upper/lower lid, pupil, nose/cheek/ear and hair intersections at real gameplay size as well as close-up. Test the direction and **speed** of eye travel and the frames between the reference poses; a beautiful isolated frame may still snap. Leave out at least two views. A good scalar score is not an art approval.

## Reproduce Pilot's fit without a reference image

```sh
npm ci
python -m pip install numpy scipy pillow playwright   # for measurement/capture only
python base/fit/fit.py reference/pilot/profile/pilot-basis.json reference/pilot/profile/pilot-observed.json reference/pilot/profile/pilot-cage-config.json reference/pilot/profile/pilot-turn.json
python base/fit/fit.py reference/pilot/profile/pilot-basis.json reference/pilot/profile/pilot-observed.json reference/pilot/profile/pilot-cage-config.json reference/pilot/profile/pilot-hair-turn.json --layer hair
python base/fit/ink.py reference/pilot/profile/pilot-basis.json reference/pilot/profile/pilot-observed.json reference/pilot/profile/pilot-cage-config.json /tmp/pilot-eye-basic.json
python base/fit/lid_brush.py /tmp/pilot-eye-basic.json reference/pilot/profile/pilot-basis.json reference/pilot/profile/pilot-observed.json reference/pilot/profile/pilot-brush-observed.json reference/pilot/profile/pilot-cage-config.json reference/pilot/profile/pilot-eye-ink.json
# Hair controls and eye/nose/brow drawing profiles; no source artwork needed
P=reference/pilot/profile
python base/fit/strands.py "$P/pilot-comb-observed.json" "$P/pilot-comb-basis.json" "$P/pilot-cage-config.json" "$P/pilot-comb.json"
python base/fit/boundary.py "$P/pilot-hair-boundary-observed.json" "$P/pilot-cage-config.json" "$P/pilot-hair-boundary.json"
python base/fit/strokes.py "$P/pilot-ink-strokes-observed.json" "$P/pilot-basis.json" "$P/pilot-cage-config.json" "$P/pilot-ink-strokes.json" "$P/pilot-naked-brows.json"
python base/fit/diagnostics.py reference/pilot/profile/pilot-observed.json reference/pilot/profile/pilot-turn.json reference/pilot/profile/pilot-hair-turn.json
npm test && npm run build
# Use installed Chromium via CHROMIUM_PATH or playwright install chromium
python tools/turnaround/capture.py dist/fit/check --angles=0,23,40,43,50,64,82,90
python tools/turnaround/capture.py dist/fit/ids --id --angles=0,23,40,43,50,64,82,90
python tools/turnaround/measure.py dist/fit/check dist/fit/check.json
python tools/turnaround/masks.py dist/fit/ids dist/fit/check.json dist/fit/check.json
# Optional for a guide you may use; the stock image reader assumes this pilot two-row layout.
python tools/turnaround/plates.py MY_GUIDE.png reference/pilot/profile/pilot-observed.json dist/fit/check dist/fit/report --cameras reference/pilot/profile/pilot-cage-config.json
npm run export:glb
npm run export:portable
```

To regenerate `pilot-basis.json`, capture the same camera roster with `--basis` and run `measure.py` on those stills. Supply manual points for a different palette, fringe, layout, or asymmetric character. Match the camera span in `reference/pilot/preview/viewer.ts` to the actual drawing scale. `--pitch`, `--head` and `--perspective` are real camera/rig changes; their images are not synthesized from the frontal pose.

## Bind a different head

- The generic components are `makeTurnLattice`, `makeSurfaceEyes`, `makeDrawingMaterials`, the observation/fit compiler, and the test bakes. Inputs are split into neutral form, turn-grid and ink/profile presets.
- Bind that character's head joint, its local anchor and rest axes, unit scale, face and hair mesh handles, and a 2-component **authored drawing coordinate** attribute. A plain albedo UV in [0,1] is not the coordinate system measured here. The material assembler returns the actual outline handle; the viewer does not guess the hull from a name.
- Make the character's own eye-width guide, mouth, eyelid envelopes, nose shape, and palette. The Pilot paint adapter additionally implements its particular brows, ear/UV convention and costume. Those are not a universal human-face model. Use the shared primitives with a different adapter if a character's drawing convention or ink style is different.
- Two rigs do not share camera or blink state. Tests put a parented camera in front of differently rotated/translated heads, verify opposite near/far classification, independent eye uniforms and the same displacement data for each fill and its ink hull. Transfer of this face fit onto a finished second character is a separate visual test, not implied by these unit tests.

## Orbital relief and occlusion
A correct individual lattice does not guarantee the skin blends between two lattices safely. Compare the SAME deformed skin with its ink and with geometric normals: `python tools/turnaround/browcheck.py dist/brow-check`. For real penetration, `python tools/turnaround/clearance.py dist/clearance` renders the lock alone and the face alone into two 16-bit camera-depth passes, then checks normal opaque-layer ordering. The Pilot profile separates the scalp from the eye band; only outlying temples tuck under the connected lock, and fringe tips retreat along true head-relative axes. At the 18, 23, 28, 32 and 40 degree diagnostic stations the warm skin protrusion across the designated lock window dropped to zero pixels. This is a local check, not a universal collision claim. Inspect the ears, bangs and eye ink separately.

## Sparse lid ink and the ear

The outer ink is measured independently from the eye opening. Between two measured brush strokes, interpolate the stroke in the local eye frame; a missing stroke is not located at (0,0). Keep pigment and aperture IDs as separate passes. A paired `--auricle-id` / `--auricle-id --uncover` capture distinguishes wrong ear placement from a correct ear hidden by the roots. The auricle and its rooted undercoat are real geometry, not a skin-colored patch on the hair.


## Three passes that prevent convincing stills from breaking in motion

1. Author connected, overlapping roots in the neutral hair mesh. Give each lock an ID, a ridge, two taper profiles and a free tip. Only the signed *residual* tip/shoulder and temporal offsets go into `makeStrandGuide`; the zero-yaw station must be zero because the real neutral cut can be asymmetric. Projected hair-boundary constraints move opaque mesh vertices, not pixels in a composited plate.
2. Use aperture and iris IDs, normal and unoccluded renders as separate measurements. A weak dark pixel classifier picked up only the iris in some pastel renders. Lower brush contrast is not evidence of an absent eye, and a material cannot draw sclera off the side of a real face. Pair a small, bounded, oblique support-volume adjustment with the physical temporal lock. The existing skull, front and profile and high forehead remain separate.
3. Check the third-quarter transition every few degrees, including held-out angles. Compare a fixed camera across both signs of zero on an asymmetric face. A missing stroke means *unmeasured*, not a point at the head origin. Test a sparse character where only one pose has extra brush data; verify both ends of a signed orbit. The source images/turnarounds are not dependencies of the runtime.

To use a different visual language, change the stroke profile (apertures, lash width and tip, nasal arc, brow direction) and the character measurements. The compiler and mesh deformation remain the same. The generic cage does not automatically infer topology, depth, occluded lock order, or a stylistically correct portrait from a single image.

## Bare-head pass, then dressed pass

Keep the approved design in view. A separately drawn or generated **bald** turn strip can reveal the anatomy of the skull, ears and eye ink. A drawn crown under thick hair or the back of an ear is an inferred design choice, never a camera-calibrated scan. Leave some views out of calibration. Compare a complete turn in both directions before restoring any fringe.

```sh
CHROMIUM_PATH=/path/to/chromium python tools/turnaround/capture.py dist/bare --bare --angles=-150,-120,-90,-60,-30,0,23,40,43,50,64,82,90,120,150,180
CHROMIUM_PATH=/path/to/chromium python tools/turnaround/capture.py dist/hair --angles=-150,-120,-90,-60,-30,0,23,40,43,50,64,82,90,120,150,180
CHROMIUM_PATH=/path/to/chromium python tools/turnaround/capture.py dist/normals --normals --angles=0,23,40,43,50,64,82,90
python tools/turnaround/bare.py /path/to/bald-guide.png dist/bare reference/pilot/profile/pilot-cage-config.json dist/bare-report
```

**Ungroomed head** disables real hair meshes, temporal roots and their ink, as well as both dynamic and baked fringe tone, while leaving the original skin, drawn eyes, nose, brows and ears active. The separate **Bare sculpt** surface-material view is not equivalent: it does not exercise the active drawing/turn corrections. Use the `--normals` pass for the *actual deformed* bare surface. `--uncover` intentionally only hides the main locks for an occluder A/B. Palette thresholds used to trace the reference do not establish anatomical truth, especially at the jaw/neck boundary.

For painted eyes separate the **opening**, the **outer eyelid ink silhouette**, the crease and the iris. Join the lower boundary of the upper ink to the same physical opening; gluing an outer tail polygon to an independently drawn arc can produce a step. `base/fit/eyelid.py` accepts explicit nasal/temporal anchors, upper and lower rails, crease and corresponding point indices around one continuous ink contour at both ends of a turn. Normalize the entire lid by the aperture height: dividing by the small upper arch alone will make the side eye unnaturally thick. Head-relative camera interpolation does not require a separate camera facing eye mesh. After profile the drawing rests on the physical side plane and its real geometry determines self-occlusion: render 90–150° on both sides to ensure no second shader replaces it in an adjacent frame.

### Which controls survive export?
The fixed-window ablation uses the same lamp, orthographic lens and bearings for each alternative. Mode `2` has a physically seated pair, static marks and movable eyelids; mode `1` is the original neutral face pen, and mode `0` is an independent directed interpretation. Only the physical path is reproduced in the standard fixed GLB. Check the original source guide for identity; rear segments of a generated video can reverse or drift and should not be assigned linearly to yaw.

```sh
npm run build && npm run export:fixed && npm run verify:fixed
CHROMIUM_PATH=/path/to/chromium python tools/turnaround/fixed_study.py dist/anime-pilot.html output/matched --angles=0,23,40,43,50,64,82,90,105,115,120,145,180,-145,-120,-90,-40
# A named blink amount really moves the lid/lash geometry; it is not a texture swap.
CHROMIUM_PATH=/path/to/chromium python tools/turnaround/fixed_study.py dist/anime-pilot.html output/closed --modes 2 --grooms bare --angles=0,40,90 --blink 1
```

## Whole-head gate
See [Character geometry and the low-poly alternative](character-geometry.md). The first checkpoint is the complete, neutral form under a *single* rigid frame convention. A radial SDF correction is not an editable vertex topology. Reference images are private inputs, not runtime data.

To reproduce the global fit from your own plain-background turn (FFmpeg, NumPy, SciPy and Pillow), mark the *actual* frame/yaw pairs in a copy of `reference/pilot/profile/pilot-head-views.json` and measure the frontal crown/chin height once. Exclude the neck and ear where they are not skull boundaries. Then:

```sh
python tools/turnaround/cranial_source.py path/to/neutral-turn.mp4 poses.json private/frames
# Inspect the literal external boundaries in private/frames/*-mask.png.
python tools/turnaround/fit_cranium.py baseline.glb private/frames/curves.json reference/pilot/profile/pilot-cranial-cage.json poses.json private/fit
```

Use a baseline GLB exported **before** the proposed cage change. The fitted grid describes the correction to that baseline. In the Pilot experiment the input had zero cage displacement; do not fit an already-modified mesh and apply its new correction as if it were the original absolute cage. Keep source material out of the code repository, and give training/holdout views disjoint membership before optimizing.

### Dense video and a frozen camera

Prefer a stable character turn video; otherwise obtain at least eight spatially distinct, identity-consistent views. Estimate object yaw from image evidence (bilateral landmarks, persistent local texture/feature tracks, optical flow and signed rear cues), not the frame number. Reversals and pauses are not new independent poses. Record confidence, source frame ID, rejects, angle convention and plausible yaw error. Scale, camera registration and neutral head pose are shared; a final presentation tilt belongs on the rig.

1. Use `base.fit.dense_turn.select_views` with frozen signed-angle holdout sectors and buffer zones, sampling roughly one observation per angular cell. `balance_observations` prevents slow-motion sections or visible outline count changing the weight of a direction. Leave full angular sectors out, including any duplicate passes through those angles.
2. For a first diagnostic, `tools/turnaround/dense_cranium.py` measures actual indexed triangle silhouettes; its analytic projection is **not** a render-level acceptance test. Refitting even one global projected pivot on train can give an apparent validation improvement that never appears in the GLB/viewer. Preserve both baseline and candidate camera parameters; never interpret a shape+camera comparison as a stationary-camera result.
3. For revision, `rendered_cranium.py` uses baseline **real screenshots** and the same registered image scale/camera across all selected training views. Optimize only local shape handles with a locked measurement origin. Retain stable mesh IDs, UVs, weights and superior/inferior controls. Track widths, centers and region-specific residuals, not a single pooled score. First render training views to check the physical response; use fixed, previously reserved angle sectors only to audit a locked candidate. `score_turn.py` measures actual before/after PNGs. Recover a known-good mesh if the fixed-camera result contradicts an analytical proxy.
4. Score the bald skull first. Exclude ears, eye highlights, jaw shadow and collar from skull constraints when they are not tangents to that surface. Fit closed ear/eye feature patches separately; restore groom and recheck uncovered features and silhouette. Save raw rendered masks/cameras locally. Neither original reference video nor trace images belong in the reusable library.

Private input schema: frame ID, signed yaw, confidence, usability, frozen fit/holdout manifest; one global orthographic registration (source dimensions, head height, crown, pivot and roll). Positive and negative directions remain distinct. Origin translation is not a tunable shape handle. All authoring-time numeric fits run offline; the exported standard glTF includes only physical geometry, materials, skin and animation.

### Editable apertures and local cartilage

An exported neutral mesh is not validated by its wireframe appearance. Remove central skin faces and reuse **the same boundary indices** on the skin and the first wall ring. Connect successive inward rings to form a cavity; a recessed tissue floor is a separate, deeper surface, not a card placed over the rim. Keep optical and lid parts independently inspectable and replaceable. The authoring operator in `base/model/anatomical-opening.ts` preserves the original external indices and mapped attributes, rejects unsupported joint seams and requires exactly one manifold contour per aperture. Reuse semantic rest coordinates rather than camera-projected measurements. `base/model/subdivision-patch.ts` refines a character-authored closed quad cage while preserving the identities of the coarse controls. Pilot’s editable quad head joins its pinna to the skull: the shared boundary feeds distinct helix, concha and lobule rings. The same indices survive fitting; the subdivided asset names its actual refined edges separately from the authoring controls.

Inspect the true depth with eyes and lids removed, relight the bare surface, and render the restored assembly through the whole turn. For a mouth, check a nearly closed neutral seam **and** a half-open/open lip pose; small corner folds or floating inner ink will be more evident there. Verify with an ordinary GLB loader, not only the authoring scene. Paired feedback can establish physical ring topology without demonstrating the final look, transfer to a different character, or motion quality.

### Fitting a physical hair leaf from more than one camera

For five Pilot fringe leaves the role records visible tip correspondences from
calibrated film views and depth-tested mesh ID passes, not a different mesh for
each drawing. Each leaf has one bounded XYZ displacement in rest millimetres;
its root stays fixed. Omit ambiguous, occluded or blue-iris boundaries. Do not
invent zeros for missing measurements. Cameras remain fixed while solving.
`base.fit.rest_handles.fit_handle` also accepts projection Jacobians supplied
by another role. A single view cannot recover the 3D displacement.

To compile the Pilot offsets without the source film or Clay:

```sh
python reference/pilot/calibration/fit_static_fringe.py \
  reference/pilot/profile/pilot-fringe-turntable.json \
  reference/pilot/profile/pilot-form.json /tmp/pilot-form-fit.json
```

Regenerate the portable fixed GLB before checking a change. The original
depth-tested PNGs and film stay private. At 201 px front head height, 22 matched
training tips averaged 5.64 → 2.11 pixels and seven tips from three withheld
video views 4.29 → 1.82 pixels. At −60° the only reliable match regressed from
1.41 to 3.00 px. These numbers measure visible tip locations, not the entire
fringe, the eyes underneath it, or agreement with an independent film.


To reproduce the measurements themselves with your own local copies of the
reference film frames and baseline role profile (Python: NumPy, SciPy, Pillow):

```sh
python tools/turnaround/fixed_study.py baseline.html /tmp/fringe-ids \
  --cage --hair-ids --modes=2 --grooms=dressed \
  --angles=0,-19,-26,-34,-42,-52,-60,19,32,44,55
python reference/pilot/calibration/measure_fringe.py \
  /local/pilot-film-frames /tmp/fringe-ids/fixed-3d-dressed /tmp/observations.json \
  --baseline-profile /local/exact-profile-used-for-baseline.json \
  --overlay-dir /tmp/fringe-matches
```

Film frames in this adapter are the original 4 fps extraction, numbered from
001. Pilot’s mapping from nonuniform motion to signed yaw and its palette are
role data. An unrelated role supplies its own stations, scale and palette;
`base.fit.visible_handles` provides shared registration, visible mesh-handle
extraction, contour peaks and one-to-one assignment. Inspect every overlay.
Use `--candidate-id-frames /local/candidate/fixed-3d-dressed --scores
/tmp/fringe-scores.json` to measure movement under the **baseline crop**, with
frozen correspondences and explicit entries for newly missing handles. Missing
matches are not zero error. For an original blueprint without offsets, the
captured origin is zero; for a fitted role, compile a correction **from its
measured baseline offsets**, retaining prior fitting instead of overwriting or
double-adding it. Replaying the same numeric record is idempotent.

An invisible mask column splits the contour; a gap between two visible regions is not a tip. Coincident reference candidates are one observation. A forbidden match stays forbidden regardless of a caller’s rejection cost. 3D fitting rejects an ill-conditioned confidence-weighted camera Jacobian before imposing its optional regularizer: a nearly parallel view that technically supplies a third singular direction is not useful depth evidence. `max_condition` is explicit (default 1000), `max_displacement` is a finite per-axis rest bound, and a failed solver is not a measurement.

For the two lateral leaves whose tips are occluded, use an outer-silhouette
measurement rather than substituting an inferred endpoint. Render the baseline
in normal light and in leaf-ID mode; render the candidate in normal light.
Keep the projection and baseline crop fixed. The Pilot adapter checks the
reference's navy exterior and the actual leaf ID two pixels inside each
baseline row. A missing eligible candidate edge invalidates the score; no
measured row means unobserved, not zero error.

```sh
python reference/pilot/calibration/score_outer_fringe.py /local/film-frames \
  /local/baseline/fixed-3d-dressed /local/baseline-ids/fixed-3d-dressed \
  /local/candidate/fixed-3d-dressed /tmp/outer-silhouette.json
```

One symmetric 11 mm rearward movement of the distal controls (roots fixed)
reduced mean absolute outer-edge error from 5.00 to 3.94 pixels across seven
observable fit poses and 4.30 to 2.10 across three frozen check poses, at
201 px front head height. Both near-front ±19° views regressed by about one
pixel. The exact front did not expose either leaf on the silhouette. Equal
weight is given to each pose, not each row. This measures those two leaves
only; recheck fringe-over-eye and ear-root overlaps on real colour renders.

#### One shared ear aperture for scalp and rear curtain (R148)
Keep the skin, ear/root, eye and anterior lock fixed. Slice one projected,
editable helix ring for the upper cap boundary and rear drape edge, not two
independently authored cutouts that meet at a spike. The projected envelope
is a neutral authoring operation and the resulting hair exports as ordinary
skinned triangles. An auxiliary generated hair film has approximate poses
and different hair/skin landmarks from its bare-head pass: ear positions
relative to the iris and complete positive/negative space are better evidence
than the area of the residual gap by itself. Merely lowering the cap removed
the exposed spike but covered the upper ear; reject that intermediate result.
In six frozen frames the local aperture overlap improved substantially on
both profiles (+90: .380 to .492; −90: .526 to .781) and at two obliques,
was slightly better at −34 (.504 to .510), and slightly lower at +32 (.556
to .545). These are local warm skin/temple/neck pixels in a fixed image box,
not exact ear labels or claims about the whole head. Do not force the real
ear to match both inconsistent generated clips at once.

### Keep a hair-volume error out of the neutral face (Pilot)
Compare the reference both with and without hair before moving an eye. Register
a single source film ruler and a fixed orthographic rig for the actual standard
asset; keep the same camera when toggling the groom. A change between those
two layers is not evidence to change the head mesh. The original drawn Pilot
front has a crown–iris / crown–chin ratio of about 0.641; the fixed asset before
the groom pass was 0.653. The lower-quality synthesized film varies by view.

Pilot's `hair.crownSeat` supplies a broad height weight, a remaining air gap and
a maximum movement to `compressSurfaceClearance`. The reusable operation
finds the nearest **actual rest-space triangle in three dimensions**, reduces
only the excess distance, and transports each front/back leaf normal. Its
application contains no camera, time, or eye-dependent rule. Intersecting rays
with a height map instead can flip fringe triangles at the temple tangent.
Check the same exported triangle indices before and after, face orientation,
new degeneracies and actual skin–hair crossings; the operator itself is not a
collision guarantee. Keep the source images outside git. Monitor the unchanged
iris, jaw and ears independently of the fitted crown and inspect both profiles
and the back, not just one front photo.

`npm run export:cage` regenerates the fixed parts/rig from the current source
before replacing the head with the editable cage. Use the explicit
`-- --input-fixed=/path/to/frozen.glb` only for a deliberate A/B with that
exact earlier asset; a pre-existing file in `dist` is not a cache key.

Offline replay, assuming the fixed camera/ruler used for this role:
`python -m reference.pilot.calibration.score_groom_crown SOURCE_FRAMES BASELINE_PNGS CANDIDATE_PNGS`.
The tool uses a source-specific near iris; it freezes the model registration
before measuring either asset and rejects a shifted eye rather than using the
candidate to recenter the result.

### Forehead openings: measure the negative shape, not only the tips

The seven Pilot leaves keep their tip identity; look for the skin openings
*between* those tips. In the film and the original frontal drawing, the central
two openings begin about 15–19 px lower than the R160 render at 201 px head
height. The source drawing and the film do not have identical oblique poses.
Compare each against a fixed, isotropically registered model camera without
bending the model per frame.

```sh
python reference/pilot/calibration/score_fringe_windows.py /local/film-frames \
  /local/baseline-colour /local/baseline-fringe-ids /local/candidate-colour \
  /tmp/fringe-windows.json --original-bust-sheet /local/1-bust-turnaround.webp
```

Baseline leaf IDs between the two outer real visible edges define the window.
No candidate may move its own crop or shrink that scored support. Inspect the
per-angle extra and missing exposed-skin pixels separately: minimizing their
sum does not by itself protect a visible pupil. The characteristic-specific
`foreheadWeb` in the Pilot profile carries the fixed drawing-space stations;
the same bounded field moves every affected original fringe sheet, with
inverse-transpose normals. Roots and tips are pinned. A safety check rejects
a field whose vertical derivative could reverse. No renderer angle or alpha
mask enters the geometry.

**Physical thickness versus ordered re-meshing.** Pilot's default fringe extrudes
its sculpted relief and reverse surface along one head-local drawing direction.
The two layers keep the same lateral footprint. This is actual glTF geometry:
ordinary viewers need no corresponding shader. The implementation accepts a
different rest axis for another ribbon. This does not make a pre-existing
folded sheet globally injective, and it cannot prevent collisions between
different overlapping locks or their underlayers.

```sh
python tools/qa/check-pilot-fringe.py /local/physical-candidate.glb
```

On the archived comparison before/after, the seven leaves were measured from
the same 55,456-triangle hair primitive with unchanged indices and bone layout.
Strict same-leaf interior triangle crossings (front and reverse together) went
from 1,101 to 14, all left in one tip; between neighbouring leaves from 7 to 6;
and against all other hair layers from 1,361 to 1,497. Fringe/skin remained
0. A chart remeshing trial reached zero within each lock but raised the
neighbouring count to 94 without a visible advantage, so it is not used. Do
not cite the first measure by itself as proof of clean hair topology.

### Pilot upper temple: fixed support-aware depth edit (R202 candidate)
The author sheet shows two visible boundaries of the long temple lock. Fixed
front and oblique constraints conflict with a large displacement suggested by
the side drawing: moving just that sheet to its legacy side-guide coordinates
improved the profile but flipped eight triangles and worsened both other
views. Instead the role moves the group of upper sheets 14 mm posteriorly
at peak influence. A sampled lateral-width chart of the actual neutral
subdivided scalp supplies only the outward displacement needed by nearby
sheets. The map is baked into rest-space positions and normals; it is not a
camera-facing effect, a mesh-wide collision solver, or a reason to move the
skull. The character's support box and weight live in its profile/adapter.

To reproduce its image check, use the original design sheet, baseline
480×520 RGB render directory, and two actual hardware/WebGL ID passes with
the same camera and depth settings (hairIDs=1; filename dressed-{angle}.png).
The original remains outside the repository:
```
python -B -m reference.pilot.calibration.measure_upper_lock ORIGINAL BASELINE_RGB BASELINE_IDS CANDIDATE_IDS
```
On the common 412-pixel crown-to-chin scale, 7 shared rows per view: front
edge errors 7.57/6.14 → 11.71/6.86 px; 26° 9.57/8.43 → 4.29/2.57; 90°
75.43/82.86 → 63.29/63.00. Thus both oblique and side edges move closer
but front slightly regresses; side **does not** match. In the affected
12,284 triangles of the actual GLB, no new degeneracy/reversal, minimum
old/new unit-normal dot 0.800. Strict geometric intersections are not
globally absent. Affected hair vs hair 1,484→1,484 (94 added/94 removed);
hair vs face 378→378 (165 added/165 removed); vs root/coat/torso each 0.
All 11 tested visible bright-iris masks remained pixel-identical. Verify
future edits against the actual signed edges and not one averaged score.

### Front / quarter lower cheek on the editable cage (R204)
Fit the **neutral low mesh**, not a set of camera silhouettes at runtime.
A small role-specific lateral displacement narrows the malar-to-jaw
transition. Preserve the shared eye, lip, nose and ear charts by counting
edge distance from their fixed controls. Sixty-two triangles in the old
chin-to-neck attachment imply 64 parent controls under the actual first
Catmull–Clark stencil: fixing these prevents the previous candidate's 25
new and 19 lost skin/neck crossings. The exported neutral and open-mouth
surfaces use the same edit, while binding and paint use the old witness.
The neutral helper accepts polygon topology and vertex IDs from any cage.

Reproduce the original-drawing registration and report the seen contours:
```
python -B -m reference.pilot.calibration.measure_lower_jaw ORIGINAL BASELINE_RGB CANDIDATE_RGB
```
On the 412px head, front left/right MAE 6.88/5.92 → 5.08/4.29 px;
quarter-view near outline 7.91 → 5.91, profile nose-relative 1.82 → 1.82.
The generated bare video is a different reference: reusing twelve
previously opened fixed evaluation poses (not new blind data), on its
200px-head scale cheek/jaw 3.383 → 3.477 and posterior neck 4.494 → 4.694
px; crown 1.903 unchanged. This is a limited trade in favor of the original
design, not multi-reference agreement.

Actual GLB affected face: 714 vertices / 1,604 triangles. Nine sampled
Lips_part levels: zero new degeneracy and zero local strict self-crossings.
Changed triangles vs hair, temporal roots, torso/neck and collar: zero
before/after; this does not assert an intersection-free entire asset.

### R211: fit the physical midface using two different observations
Pilot's original colour turnaround defines the nose silhouette. Its matching
artist-drawn normal study suggests roll-off between the bridge and the cheek;
it is not a scan or a calibrated normal map. The old physical skin produced a
long central ridge in both interpolated and geometric triangle normals. A
nine-coefficient, compact rest-space field was fitted to 206 visible front
skin samples in 124 image bins plus the right profile. It displaced 29
actual low control points. Keep the 26° oblique out of this fit; move no camera.
All eye, outer-ear and mouth ring controls **plus their immediate neighbours**
are pinned. Both neutral and opened-mouth skins get the same rest change. The
existing short solid nose nib is re-seated on the actual final skin triangles.

Starting with the unedited R204 standard GLB, matching original, normal sheet
and baseline dressed-0/90.png renders from the author-camera rig:
```sh
python -B -m reference.pilot.calibration.render_rest_normals BEFORE.glb PASSES --angles=0,90
python -B -m reference.pilot.calibration.fit_nasal_rest DESIGN.webp ORIGINAL_NORMAL_STUDY.webp BEFORE.glb reference/pilot/profile/pilot-neutral-quads.json BASELINE_RGB PASSES fitted-rest.json
python -B -m unittest reference.pilot.calibration.test_nasal_rest
```
The numerical fit requires NumPy/SciPy/Pillow; the optional capture uses
installed Node/Three, Playwright and Chromium (`CHROMIUM_PATH`). In PASSES,
`0` denotes interpolated view-space normals, `1` derivatives of actual view-
space triangle coordinates, `2` a depth-tested visible-part ID, `3` ordinary
GLB PBR. No reference PNGs, hidden pixels, or normal maps ship in the model.

On a common 412px-high head, the held-out 26° visible-skin normal *image*
error (mean degrees) went 18.97→18.03 for smooth and 19.58→18.61 for
triangle normals. Direct 90° colour-profile MAE went 8.75→6.74px over 61
rows, or 1.82→0.82 after separating the existing 7px shared lower-face shift.
The latter figure is not a whole-head score. Illumination and front-colour
appearance barely changed. The physical export moved 155 Face vertices/336
faces, peak 2.49mm. Left/right eye rings (392 points each), ear rings (748
each), mouth rings (308), all morph deltas and all 1,171 animation channels
remained identical. Nine sampled mouth poses had no strict intersections or
new degeneracy in the changed region; nose ink against skin also had zero.

### Central fringe roots: shape follows ribbon width (R212)

The author's front crown sweeps across a broad surface; the old narrow strip
roots each carried a full ridge and converged into a fan of dark spokes.
`rootReliefGain` bounds a polynomial crest using physical strip half-width,
ridge bias, exponent and allowable transverse slope. Only Pilot's five inner
leaves opt in; the original free section returns over length fractions .32–.62.
The same gain also fades each opted-in root's sideways offset. This isn't a
whole-skull resize, a change in lighting, or a camera-dependent hair shape.

Run the normal renderer above for the two real GLBs (angles 0,26,90) and use
the same two 480×520 RGB-camera directories for colour and registration:
```sh
python -B -m reference.pilot.calibration.measure_crown_section DESIGN.webp ORIGINAL_NORMAL_STUDY.webp BEFORE_RGB AFTER_RGB BEFORE_PASSES AFTER_PASSES
```
The output keeps the central and lateral bands separate. It reports the angle
between normal colours five horizontal pixels apart and angular image error,
not geometric distance to the Drawing. Across the central band, the frontal
author / old / new mean changes were 3.73 / 11.33 / 2.55 degrees, and the
withheld 26° view was 4.70 / 8.35 / 3.10. The new central crown is slightly
flatter than the study; the original lateral highlights remain more layered.

At a per-coordinate change threshold of 1e−8 m the GLB edit moves 1,370 hair
points on 3,190 triangles, with no new degeneracy or flipped face (minimum
old/new normal dot .521). Inside the changed region strict hair-to-hair
intersections go 714→466 (180 new, 428 removed), not zero. Changed hair
against the face, temporal roots, torso and coat remains 0→0. The role
pigment is baked again from the new static drawing coordinates; only 2,319
of 4,194,304 RGB texels change, with alpha unchanged. The pigment is
intrinsic, not illumination baked into the mesh.

Each opted-in leaf has two indexed shell sections (10 of the 76 components
move). All 180 added explicit intersection pairs are within previously
intersecting component pairs at the central roots, not new free-tip contact;
four existing component pairs increase their triangle-pair counts. This
component-level result and the per-triangle reconciliation are distinct.


### R214: distinguish a camera roll from an image rotation

A former diagnostic independently reconstructed the fourth authored camera with **+3.5° local camera roll**. The actual RGB viewer uses **−3.5° local camera roll** at yaw 26°, pitch −2.3°. That 7° difference invalidated its claimed same-camera registration. This correction supersedes the obsolete 26° normal/semantic measurements, not the published NPR colour comparisons. Original head GLBs were kept fixed; nothing was resculpted, relit or refitted to repair the score.

The shared Pilot camera implementation is `reference/pilot/calibration/author-camera.ts`. For the authored sheet, capture the live viewer with `pilotStudy.captureAuthor(yaw)`, not a hand-interpreted roll. To confirm a separate GLTFLoader capture against the actual preview, run:

```sh
npm run build
python -B -m reference.pilot.calibration.capture_author_cameras dist/anime-pilot.html camera-receipt.json --angles=0,26,90
python -B -m reference.pilot.calibration.render_rest_normals MODEL.glb NORMAL-OUTPUT --angles=0,26,90 --expected-cameras camera-receipt.json
python -B -m unittest reference.pilot.calibration.test_author_camera
```

The gate compares the viewport and all 16 entries of **both world and projection** matrices before saving a frame. Sharing a yaw label, matching focals, comparing just projected widths, or eyeballing an iris line is insufficient. For unrelated illustrations recalibrate pose and scale. These pre-existing source poses were not re-estimated.

* R211 (nose): old, withdrawn 26° image normal error **25.99→25.14° / 26.68→25.78°** (interpolated / triangle). Corrected 7,591 visible pixels: **18.97→18.03° / 19.58→18.61°**. The front reference, profile colour constraint and physical intersections do not depend on this view.
* R212 (central hair root): former author / before / after 5-px normal variation **4.70 / 10.54 / 3.05°** is withdrawn; **4.70 / 8.35 / 3.10°** on the calibrated 26° plane. Absolute smooth-normal image error **13.17→11.65°**. At 0°, unchanged **3.73 / 11.33 / 2.55°**. The illustrated normal colours are visual direction, not a measured ground-truth geometry.
* Separate, default-off light research: the incorrect 26° skin mask had 704 pixels in its inner (4–9 px) band. Correct camera: 687. One suggested lamp produces median **226/181/171** instead of the former **223/178/168**; author **222/177/170**. Farther out (9–15 px) the corrected value is **236/195/182**, versus author **249/231/218**, and the opposite lamp gives **216/167/160**. Neither source luminance nor this shadow was baked into the asset; keeping the default unchanged remains appropriate. Ordinary PBR and custom NPR were checked separately; their material colours are not interchangeable.
* Three actual immutable models used the corrected ordinary loader. The discrepancy from the live 26° camera was below 9×10⁻¹⁶ in its world matrix and zero in its projection. Independent of shader colour, the two visible iris-pigment centres in the 480×520 ordinary render then lay within 0.8 px of their NPR counterparts; the old far iris was displaced by roughly 14 px vertically. A fresh readback of the archived RGB viewer at six views reproduced its published colour images pixel for pixel. 0° and ±90° were never assigned the 26° roll.

Retrospective scope: 21 earlier private normal, PBR, and shadow diagnostic scripts copied this sign convention. A previous before/after or blink pair produced by the same script is still a pair from the same physical camera. A claim that its single oblique PBR frame is pixel-registered to the original or to the published oblique NPR frame is **withdrawn**. The other camera poses and direct mesh/animation tests are unaffected. Private historical outputs were retained, not overwritten; only acceptance-critical 26° diagnostics were re-rendered.

A follow-up eyebrow/upper-fold study on these verified cameras did **not** change the accepted character. In the reference profile, the visible brow lies behind two opaque locks on the model; projecting it onto the underlying skin and moving the whole brow would not expose it, and the authored oblique view did not support that movement. A separate physical upper-fold candidate reduced centreline error only on overlapping columns (the profile shared 11 of 21 supported columns), but made the whole stroke look straight and sharp. It was rejected. Use the contour and its full visible extent, not only error over the intersection.
