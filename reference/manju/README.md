# A fixed-geometry anime head from two independent turnarounds

**Question.** How far can we get using a single camera-independent 3D head and
hair assembly, before adding any camera-specific corrections? This is a
head-and-shoulders study, not a full-body production asset. No source video
frames, painted face textures, finished meshes or audio are distributed.

## Current verified portable R77 (no Clay dependency)

The latest selected fixed model is the `observed67` assembly plus
`groom-safe` front-flow, `observed75` crown-envelope, and `shifted` lower splayed-fringe refinements. The `satin` style replaces only the old forty sharp pigment patches with continuous opaque surface-attached RGB geometry. It retains the validated semantic
eye/mouth/ear head, four genuine shape targets and two clips, physical
neck tone and the attached jaw line. Select this explicit configuration,
not the early experimental browser demo below:

```sh
npm ci
node tools/manju/export-semantic-morph.mjs dist/manju/current --ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --fringe-taper=shifted --glint-study=satin --cheek-fit --jaw-fit --neck-tone=short --jaw-ink
node tools/manju/build-morph-readback.mjs
python tools/manju/capture-portable-hair.py dist/manju/current/semantic-rig.glb /path/to/private/current-views --steps 12 --still-only
```

The generated ordinary `dist/manju/current/semantic-rig.glb` loads in a
standard GLTFLoader or usual glTF tool, with no private source videos.
These commands generate the asset locally; do not commit generated meshes
or reference frames. Current experiments, exact hash receipts, optical
limitations, fit/holdout, and the rejected five-lock and first crown proposals are described
in [observed sculpt milestones](OBSERVED-SCULPT.md). The character remains
a head-and-shoulders reference, not a finished production/full-body asset.

## Historical browser prototype (no Clay dependency)

From the repository root, use Node 20 or later:

```sh
npm ci
node tools/manju/check.mjs
node tools/manju/check-joins.mjs
node tools/manju/build.mjs
```

Open `dist/manju/index.html` in a WebGL2-capable browser. It is self-contained
after building. Drag the angle slider, play a full orbit, or remove the hair.
The browser only changes the camera. Cranial sections, nose/lip relief, ear
pinnae, curved whites, irises, lashes, solid locks, fringe and inner rose
lining remain fixed. Iris highlights and hair sheen are fixed to surfaces.
There are no sprites, photographic projections, look-at constraints, yaw
morphs, custom portrait shaders, alpha cutouts or per-view eye reprojections.
Object-space toon lighting, vertex pigment, and a static silhouette hull are
allowed. The inherited Pilot character is not the model used by this entry.

## What was measured

Two [reference clips supplied by the artist](https://x.com/manju_summoner/status/2136820990806217183)
show a bald bust and a clothed, long-haired character. Each visual track is
720 × 1280, 240 frames, 24 fps, 10.000 s. The
[re-upload of the bald turn](https://x.com/manju_summoner/status/2136823143461429301)
is not a third view set. The [finished-model video](https://x.com/manju_summoner/status/2136748498926338163)
(735 decoded frames) is a qualitative comparison, not input geometry.
The accompanying [prompt discussion](https://x.com/manju_summoner/status/2136972521618723050)
does not establish that the original artist used this method or never used
view-dependent corrections.

* The bald front spans approximately y=125–653 in the source; the widest
  cranial row is about 434 px. Eye centres are near (276,480)/(456,460).
  The roughly 6° inclination of this eye line is **not** built into asymmetric
  socket heights. The underlying geometry is neutral; the front remains posed.
* Near profile reveals an actual forehead recess above a small protruding
  nose and a sloping chin-to-jaw line. The crown, cheek sections and depths
  in `profile.mjs` are original scalar measurements/estimates, expressed in
  chin-to-crown units. The iris is a clipped curved surface rather than a
  billboard. Shell depths are inferred, not a scan or a calibrated camera solve.
* Use manually selected views rather than linear timestamps: bald front,
  oblique, near-profile and back are taken at 0.00, 1.75, 3.25, 5.75 s;
  hair views at 0.00, 2.02, 3.15, 5.75 s. At 2.50 s and 3.125 s the bald
  nose points to opposite screen sides. Repeated/held views are present.
  The source poses and our nominal yaw angles are not exact geometric ground truth.
* Crown volume, dark outer mass, asymmetrical front fall, rose lining, and a
  single cowlick are fit from the separate hair clip. A sailor collar, bib, neckerchief and cropped sleeves provide scale at bust level; skirt and lower body were not reconstructed. Back features hidden by the hair are extrapolations.

## Independent checks

The original prototype and multiple independently rendered revision passes were inspected. The first ear collapsed
edge-on and the rear cap showed a horizontal seam. A continuous crown-to-tail
surface, angled pinnae with partially buried rims and separate curved eye
pigment layers replaced those constructions. For the resulting numerical
checks and remaining deficiencies, see [measurement notes](MEASUREMENTS.md).

To reproduce the private QA with locally supplied **silent, video-only** MP4s
called `bare.mp4` and `hair.mp4`, install Python Pillow, NumPy, SciPy,
Playwright, Chromium, and FFmpeg/ffprobe. PNGs, source videos, and private
comparison sheets are not dependencies of the public model.

```sh
python tools/manju/capture.py /path/to/private/renders --orbit
python tools/manju/compare.py /path/to/private/videos /path/to/private/renders /path/to/private/qa
python tools/manju/measure.py /path/to/private/videos /path/to/private/renders
python tools/manju/overlay.py /path/to/private/qa
python tools/manju/close-inspection.py /path/to/private/videos /path/to/private/renders /path/to/private/qa
python tools/manju/bust-sheet.py /path/to/private/videos /path/to/private/renders /path/to/private/qa/hair-bust.jpg
node tools/manju/ear-projection.mjs
python tools/manju/orbit.py /path/to/private/renders /path/to/private/qa/fixed-orbit.mp4
```

If needed set `CHROMIUM_PATH` to an installed Chromium executable. Each orbit
has 72 independently rendered 5° poses, not interpolated input images.
`base/neutral-study/` provides generic object-space primitives;
`reference/manju/` owns this character and its settings;
`scratch/manju-study/` describes the adapter boundary for future characters.

### Fixed front-collar hair fit

For the optional source-verified distal long-lock correction and its exact
ordinary asset checks, see [front-lock-shape.md](front-lock-shape.md). This
role edit preserves the R77 head/expressions and documents remaining
transition contacts separately from the repaired free ends and cloth.

### Shorter posterior lining return

The optional [rear-return-shape.md](rear-return-shape.md) records the fixed
R85 free-end role vertex edit, its rejected naive depth move, and exact
ordinary asset/physical-surface checks. It preserves the R84b baseline
head, all garments, and all prior selected contacts.
