# Portable static facial construction

The default accepted outer cranium and lower-face cage stays fixed as the head turns. R88 passed independent ordinary glTF rendering; the figure is not assumed to match every feature. A single rest camera was registered once. See [lower-face acceptance](acceptance-pilot-lower-face.md).

The **historical fixed-optics control** below (`export:fixed`, prior to replacing the head) contains welded orbital walls on both sides, a lip opening and a pair of independently bound real eyes, brows and physical lashes. `npm run export:fixed` followed by `npm run verify:fixed` checks the file without loading a project shader or character code. The separate HTML study also supports diagnostic flat ink and optional camera-directed ink; these are not exported as a promise of identical engine shading.

- **Orbits:** 42 shared rim vertices on each side; three indexed wall rings reach a recessed floor 5.8 mm behind the skin. Removing the optical parts reveals real cavities, including at a three-quarter view. Mesh corners are still angular at this sampling density.
- **Mouth:** one physical slot with 58 rim vertices, four wall rings and a 3.45 mm recess. The `Lips_part` morph acts on the perioral skin and inner lining. In an ordinary renderer neutral, half and full poses keep one continuous opening; no phoneme rig is implied.
- **Blink:** the lower tarsal border rises through 38% of the aperture and the upper descends to meet it. Both skin caps use the neutral skin material, corresponding normals and correct mirrored winding. To play a continuous blink `q` in any glTF engine, set weights on every mesh with those keys, including lashes and waterline: for `Blink_1_3, Blink_2_3, Blink` respectively use `max(0,1-abs(3*q-k))` with `k=1,2,3`. Test both eyes under PBR at open, partial, closed. Independent front counts of blue pixels opened → partial → closed: 428/420 → 156/154 → 1/0; side 136 → 60 → 0. A few blue edge pixels remain near 120 degrees and a short outer lash remains at full closure.
- **Ears:** character-authored helix, concha, crura and lobule controls evaluate through a generic closed subdivided patch. Each ear is a distinct 1,802-vertex rigid component mounted to the head. It is *not* a welded continuation of the skull. Inner ink remains somewhat elongated.
- **Silhouette ink:** the NPR viewer distinguishes nasal marks inside the face from the actual outer silhouette, using the filled face as the stencil. Normal GLB lighting is intentionally a separate test. Source frames and private videos remain outside this repository.


## Editable Pilot asset

For the current character, follow `npm run export:fixed && npm run export:cage && npm run verify:cage`. The second step substitutes a single authored Catmull–Clark surface with *welded* ears and actual orbital/perioral rings; the first step alone does not contain this head. See [editable-head](editable-head.md) for the portable output, mesh editing and independent acceptance scope.

The upper-lid neutral pose is an authored physical fraction of lid travel. Rest positions and all three glTF blink targets must be baked together: the zero-weight mesh is already relaxed; the final key still closes to the same seam. Lower lashes are optional, physically rooted tapered strips; they follow the lower tarsal edge throughout the blink. Both are ordinary geometry under standard glTF loaders. The iris is a stationary corneal chart; tapered strokes, coloration and catchlights accompany the physical globe rather than the viewer. The browser and the portable texture use the same role brush. These are rest-pose appearance refinements, not separately authored pictures from each direction.

### Keeping a portable blink on the finished cornea

If an authored globe is seated, reshaped or recentered after the eyelid rig was made,
resample the authored cover onto the final corneal disk before exporting. Transport
both the resting cover and its three shape targets; a retopologized head additionally
requires resampling the lid's lit skin colour and normals from the final head surface.
An independently loaded glTF uses **relative** position and normal morphs, unlike the
absolute targets in the original authoring scene. The open, calligraphic upper lid
has its own profile and meets the physical cover during closure. The mark contracts
to the tarsal seam; there is no camera-dependent eye replacement.

After exporting the editable head, run:

    python tools/qa/check-optic-contact.py dist/anime-pilot-quad.glb --check

This tests strict intersections of each real lid cap against its corneal surface at
nine blink amounts, on both eyes. It does not prove that all other facial parts
are collision-free. Independently render the actual file in a standard glTF viewer:
compare shaded skin, feature IDs, and eyelash shape at rest, partial and full closure.
At the verified milestone, visible eyeball-ID pixels at full closure were 0/1/0/0/0
at 0/+40/+90/-40/-90 degrees in the independent test camera, down from 79/56/24
at the first three earlier poses. That is not perfect occlusion for every view:
open eyes at +/-120 degrees still expose narrow slivers, and the closed lid crease
is stronger than a simple drawn line.

### Painted catchlights on a mirrored corneal chart

Left/right eye UVs are anatomical: their positive horizontal axes point
toward opposite temples. Mirroring the whole drawing therefore makes two
catchlights suggest opposite light directions. A character can set
`irisBrush.headAlignedGlints` to mirror only each right-eye light offset on
this chart; iris fibers, pupil and real eye surfaces are not changed. This
is a *fixed painted* lighting convention, not a physically moving reflection.
WebGL and the portable export use the same brush. The standard GLB stores
two ordinary embedded corneal textures keyed by the explicit left/right
eye part tags; a default brush still shares one texture.

The checked Pilot profile changes no 3D rest/pose data. At the catchlight
centers its two exported pigment images read RGB (250,251,251); at the
opposite chart location they read (45,66,132). Check both eyes in an
unmodified GLTFLoader, rather than judging a single front eye in isolation.

### Measuring the visible eye rather than the size of its ring

Pigment spacing and canthus position are separate observations. For the
Pilot drawing, run `python -m reference.pilot.calibration.score_frontal_iris
DESIGN_SHEET FILM_FRONT FIXED_FRONT ...` on the untouched native layouts.
The register is the crown-to-chin length for that same source; neither
eye is individually rescaled. The design and film measured .321 and .319
head heights between their colored iris centers. The former asset measured
.301. Changing the character's fixed chart center improves this feature
without rotating the gaze to follow the camera. Distant and profile cameras
still matter: front spacing by itself cannot certify eye likeness.

For a painted under-lid shade, obtain the **actual neutral upper cover** in
corneal chart coordinates with `python -m
reference.pilot.calibration.bind_lid_wash PILOT_GLB --side L` (also check
the right side). It reads the resting cover on the final portable globe
and interpolates its true optical UVs on the triangles. Store that rim with
the role's wash depth, feather and strength. The base brush samples a smooth
narrow shade under the rim; it does not replace the lower white, darken the
pupil, change occlusion, or simulate a moving scene shadow. On Pilot, using
normalized iris height alone put the previous shade threshold above nearly
the entire visible temporal white.

### Sparse lower eyelash strokes

Three short physical strokes stay separate from the lower waterline. Their
positions, lengths, nib sizes and pigment are role data. The exported strokes
follow the three ordinary blink shapes of the adjacent lid; they do not use a
screen-space stroke or a special depth mode. Strong outlines around the whole
eye are not a substitute for these separated marks.

To check a fresh asset, add `--lower-ink` to the `check-optic-contact.py`
command above. The opt-in gate finds **every** same-side lower lash; it checks
each against the lower cap and cornea and fails if the requested ink is
missing. In this profile both left and right passed at 19 blink samples,
with 228 lower-stroke/other-surface pairs checked. This checks strict triangle
crossings, not whether every pen is seen in every view. Ordinary depth-tested
front and three-quarter renders were inspected separately.

### A truly closed optical housing

The finished caps can differ from their authoring chart after the corneal shape and socket seating have been applied. Re-evaluating the material sidewalls from an iris UV produced a 1.168 mm crack in the historical portable asset. Bind each sidewall to the *finished 3D boundary positions* of its two caps, checking every edge has opposite incidence. Independent pigment/normal charts may have separate indices; their material seams have bit-identical positions. Both exported Pilot globe shells then have Euler characteristic 2, zero boundary/nonmanifold/misoriented edges, positive volume and zero observed strict interior triangle intersections.

The role's posterior annular bevel thins just the temporal shell edge along actual back-to-front chords. The front cornea, iris pigment, lash curves and eyelid morphs stay fixed. In the matched profile observation, a thick brown lower-outer crescent becomes a narrow visible margin; the illustrated upper lash and iris still have a different shape.

The following checks read the exported geometry; no project viewer is loaded. Run the first on the editable asset, then the second at the blink amounts you need. Use more samples for a release: the measured role check used 19 equally spaced amounts, inclusive of 0 and 1. Discrete strict triangle tests do not certify continuous or coplanar separation.
```
python -m reference.pilot.calibration.globe_solid dist/anime-pilot-quad.glb --check
python tools/qa/check-optic-contact.py dist/anime-pilot-quad.glb --ink --lower-ink --housing --poses 0,.25,.5,.75,1 --check
```

### The ear and its surrounding hair have one rest placement

Use the original artist's turnaround for identity. Keep synthetic turntables
as a separate observation, since the same feature can sit in a different
place in those frames. For example, at 206 px crown-to-chin, the original
true profile puts the back edge of visible ear skin 115 px behind the nose
tip. The two sides of the auxiliary movie give 96 and 104 px. Fitting the
latter without checking the former displaced the whole temple.

The Pilot role owns an ear/temple/side-lock rest layer in
`profile/pilot-form.json:temporalRest` and `model/temporal-rest.ts`.
It translates the original neutral **control vertices before subdivision**,
not their projections. Evaluate that same smooth displacement on the
separate hair and root meshes; transport their normals by its local
inverse transpose. A posterior lower anchor prevents the drape from
pulling off the collar. Local rotation and existing skinning still belong
to the original rig. This is not a view-dependent correction.

With the same camera, the earlier editable model gave 103–104 px
nose-to-visible-ear-back; the rest sculpt gives 115–116 px. The front
edge initially reached only 87 px vs 97 px in the drawing. The final forelock
rails make that 92 px on both sides; matching the rear edge alone would have
hidden the front placement error. Check both
edges of the lock along its full height as well as the fixed 26-degree
oblique and the reverse profile. The independent measurements (role palette
and camera, no recovered ground truth for hidden features) are replayable:

```sh
python -m reference.pilot.calibration.score_temporal_placement ARTIST_SHEET POSITIVE_PROFILE NEGATIVE_PROFILE --aux-film PRIVATE_FRAME_DIRECTORY
python -m unittest reference.pilot.calibration.test_temporal_placement
```

The support preserves head and lip indices, ear rings and blink positions.
The exported lid normals and skin colour are resampled on the finished
face as before; they are not guaranteed bit-identical to earlier releases.
Three-angle pictures do not certify all hair-layer contacts. Compare the
sets of true triangle pairs before and after, not just their net count.

The two independent curves of the *anterior* lock are interpolated along
its rest height, not in screen space. Its root, hem and bilateral skinning
stay attached and its own two split ends follow it. A shoulder strand
shares the same shading class but has a different physical attachment;
identifying both as the same modelling component folded eight real
triangles. The accepted component binding applies the new guide
(`frontLockRimDepthMm`) only to the long lock and those two split ends.

On 36 shared scanlines (130–200 on the 206-pixel crown-height plate), mean
absolute error of the anterior and posterior hair edges against the
original drawing drops from 7.00/5.97 to 2.25/2.50 pixels on one side and
from 7.03/5.92 to 1.64/2.58 on the mirrored comparison. This does not
turn one authored profile into two independent source views. No background
has reappeared on the 42 checked far-cheek rows at 26 degrees or in the
two profile windows behind the neck. The neighboring lower-cheek-to-lock
measure moves from 57 to 53 px (target 57), so the improvement is one in
the whole continuous edge, not in every visible distance.

Relative to the temple-only model, 1,082 hair vertices and 1,846 faces
change. Triangle normals remain on the same side (minimum dot 0.318),
with no newly degenerate faces. The model retains existing layered-card
overlaps: affected hair/hair strict intersection pairs move from 748 to
824 (309 new, 233 removed); affected hair/skin 248 to 228 (166 new, 186
removed). No change is an assertion of zero contacts for the whole head.

### Keep the eye socket and its moving surfaces in one coordinate frame

The artist's original profile and front view constrain different dimensions.
At a consistent 206-pixel crown-to-chin scale, nose tip to visible blue iris
is 33.8 px in the authored profile; the auxiliary turntable places it at
about 25–27 px. This role uses the artist sheet for identity. Do not adjust
the rendering camera or the nose to reconcile two different drawings.

Pilot's `opticalRest` profile controls a stationary 7.6 mm depth translation
of the orbital band and a lower-opening expansion of at most 2.95 mm.
Translate the low-cage orbit (before subdivision), closed eye assembly,
both eyelids and their drawn strokes together. The independent rest-frame
operator preserves the *absolute surfaces* of each expression by mapping
the rest and each target separately; relative morph deltas are recreated
afterward. Normals use the local inverse transpose. Mapping the neutral eye
alone breaks the lids at intermediate blinks. No camera, viewport position
or per-angle shape switch participates.

To replay the visible pigment check, pass the unchanged 2000×1125 artist
sheet and the three physical renders, in that order:

```sh
python -m reference.pilot.calibration.measure_authored_eyes ARTIST_SHEET FRONT.png OBLIQUE.png PROFILE.png
```

With this rest profile the true side nose/iris distance moves from 25.52 to
32.87 px; at twice that head scale the two front blue spans grow from 24/26
to 29/31 px in height (artist: 32/32). The unchanged approximate 26-degree
camera also moves the near pigment toward the original rather than away:
(251.38,263.18) to (257.81,266.81), target (266.32,267.87). These are
image-space observations of the visible iris, not eyeball dimensions or
a complete-face score. A three-view plate must still show the full face.

Audit both rest geometry and moving layers in a standard glTF consumer.
The 18 sampled blink values have no strict intersections in the 1,152
tested lid, globe, housing and pen comparisons. On the changed face domain
there are no rest self-crossings, flips or new degeneracies; hair/skin
contact pairs remain present (532 to 510, including 258 newly touching
triangle pairs). At a bare, rear-oblique 120-degree camera a thin globe
edge remains visible even at full closure; the enlarged opening increases
that residual. The source's outer upper-lid brush shape is also not
fully reproduced. Do not interpret the sampled tests as a proof of zero
visible contact in every pose.

### Fixed alar plane and nose nib

Pilot's original front and oblique drawings leave a small warm facet above
a short, tapered nose mark. The offline model assigns that tint to 19
existing skin vertices and seats a single physical pen on the surface
using the dimensions in `pilot-form.json:nasalPlane`. No skin positions,
indices, facial motion or camera logic change. The profile silhouette is
unchanged. The oblique facet is still paler than the source.

### Bind an indexed ink ribbon to the moving upper lid

An outline alone is not a safely deformable brush: a triangulation can
span several regions of changing support depth. `base/model/ribbon-chart`
cuts the outline at ordered stations, gives adjacent sections the same
boundary vertices, and triangulates the resulting short strips. It
supports concave and forked nibs. `brush-margin` takes the owner's signed
rest axes and actual lid margin vertex IDs; it seats the lower ink edge
with bounded travel and a smooth taper at each end. Pilot supplies its
measurements under `reference/pilot`. The export contains physical
geometry and ordinary glTF blink targets, not a camera-driven effect.

In the verified level-one asset each upper brush is one indexed disk
(458 vertices, 764 triangles, one 150-edge boundary). Ordinary glTF
readback found no strict self-intersections, flips or degenerate faces
on either brush at nine sampled rest-to-closed poses; the previous pen,
even after welding identical positions, had 52, 260 and 542 strict
self-crossings per side at rest, half and full closure. The 18-pose,
1,152-comparison lid / globe / housing / ink suite remained clear.
Paired source and fixed-camera images separately show the open oblique
pen no longer floats above the upper margin. `measure_tarsal_seam.py`
reports remaining visible gap columns from a labelled semantic image.
The outer stroke is still somewhat thick and square in profile. The
small, pre-existing rear-oblique globe edge remains at full closure.

### Distinguishing the dark pupil from the visible iris

The dark core and the visible blue iris are different things to fit. In the authored front and oblique Pilot drawings, at a common 412px head height, the visible near iris is about 30–31px wide by 32px high. The earlier open-eye rendering already had that outer extent, yet the inner pupil looked vertically elongated. Over three independent dark-blue intensity thresholds the original front core spans 8–9 by 9–12px and the oblique core 7–9 by 10–12px. The earlier render on both angles was about 10–11 by 17–18px. An intrinsic compact core (both the base edge and its internal fill) gives 8–10 by 11px front and 9 by 11px oblique, without moving an eyeball, enlarging eye white or making a camera-dependent swap. The source oblique iris is positioned farther toward the ear; this is a separate residual.

Run `python -m reference.pilot.calibration.measure_authored_eyes SHEET FRONT OBLIQUE SIDE`. By default these current model cameras have 382px crown-to-chin versus 322px for the original sheet. Select `--model-head 391` for the older camera registration. A dark core connected to another dark feature or clipped by the optical safety margin is not counted: no supported profile measurement is better than an invented narrow pupil. Judge the 90° eyelid and temple independently from the fixed poster and ordinary GLB; a different iris paint alone cannot correct their geometry.
