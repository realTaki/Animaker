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
