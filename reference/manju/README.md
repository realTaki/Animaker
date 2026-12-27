# A fixed-geometry anime head from two independent turnarounds

**Question.** How far can we get using a single camera-independent 3D head and
hair assembly, before adding any camera-specific corrections? This is a
head-and-shoulders study, not a full-body production asset. Original source assets are not redistributed. The authorized private [role input archive](../../inputs/README.md) contains reference visuals, not generated ordinary meshes or audio. The authored editable geometry is role source.

## Current verified role: R85, one canonical entry (no Clay dependency)

The one current role selection is `current-profile.mjs`. It builds the
accepted explicit R77 face/neck asset and fixed multi-layer hair with the
R84b collar-clearance and R85 short posterior lining edit. It is not the
historical `makeBust` demo. From the repository root:

```sh
npm ci
npm run build
npm run preview
```

Open `http://127.0.0.1:4173/` on the computer running that preview. Use the
ordinary loader to drag/rotate the actual 3D model, change camera pitch,
zoom, hide hair, select one of the actual facial morphs, or play the two
original `Blink` and `Mouth` glTF animations. The current viewer renders
only the verified ordinary asset; it never falls back to the legacy model.
If opening `dist/manju/index.html` directly from a file browser, choose
`dist/manju/current/semantic-rig.glb` using its file picker instead of HTTP.

To create the same verified ordinary asset without the viewer, or the
same actual geometry audit without an export, use the same canonical
selector rather than assembling historical options:

```sh
npm run export -- /path/to/new-output
npm run audit:current -- /path/to/new-audit
```

`npm run build` produces `dist/manju/current/semantic-rig.glb`, its morph
manifest and verified current receipt, plus lightweight `dist/manju/index.html`.
`npm run export` defaults to the same GLB path. The commands read the
actual generated GLB with a standard GLTFLoader and refuse a different
SHA-256/ordered physical geometry receipt rather than silently showing an
older or unverified model. Previously differing generated output is
preserved under its checksum before replacement. Audit refuses to overwrite
an existing audit destination. The approved reference inputs are linked above. Generated GLB, QA overlays and other diagnostic artifacts remain external.

The currently verified ordinary asset is 8,419,408 bytes, SHA-256
`2121a8fd1813666699f9509f17d73209c525271c51ff18cab6d98ec6bb475742`
and its ordered actual head + 73 physical hair P/I receipt is
`86966e25921b167be33551a63b582284995fd67d930c7533af1c7ba7724f6319`.
It contains 28 animated meshes and the two real glTF clips, with no Clay
or view-dependent geometry. It is a head-and-shoulders role, not a full-body
production game character and does not yet have hair/cloth dynamics. The
source resemblance, facial styling, dark outer hair coverage, and existing
physical layer contacts remain incomplete. R84b and R85 improve specific
verified regions and do not show all-hair collision clearance.

### Working from new character references to an editable current model

Keep reusable, character-agnostic subdivision, surface, exact collision and
geometry-receipt functions under `base/`. Character measurements, the
actual explicit authoring low/high geometry (`head-authoring-r77.json` here),
semantic labels, saved true shape endpoints, garment/hair source, and
verified role selectors belong under `reference/<role>/`. New role
experiments belong under `scratch/<role>/` until verified; approved private visual inputs stay in the role’s `inputs/` archive; render evidence/diagnostics stay separate. Prefer a coherent 360-degree
reference; otherwise use at least eight real reference angles, keep a
common camera/pose convention, distinguish AI-image disagreement from
geometry, and hold out source views. Start from a small explicit semantic
cage, refine locally with actual source-contour overlays, preserve the
ordered indexed topology and morph identity, and check actual full mesh
crossing, attachment, real portable export and real rendered holdout/poses
before selecting a new single current role. Use true fixed geometry rather
than solving each image by changing the character with camera yaw.

An existing role should use its explicit verified asset and typed high/low
semantic edit tools, not regenerate it from several competing parameter
sets. Final ordinary GLB and actual geometry receipts belong to the chosen
role version; change `current-profile.mjs` only as part of an independently
qualified new-role promotion. Explicit previous research flags are retained
for reproducibility in the linked historical studies, not as an alternate
default. See [observed sculpt milestones](OBSERVED-SCULPT.md),
[front-lock-shape.md](front-lock-shape.md), and [rear-return-shape.md](rear-return-shape.md).

## Historical browser prototype (no Clay dependency)

From the repository root, use Node 20 or later:

```sh
npm ci
node tools/manju/check.mjs
node tools/manju/check-joins.mjs
npm run build:legacy
```

Open `dist/manju/legacy/index.html` in a WebGL2-capable browser. It is self-contained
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
called `bare.mp4` and `hair.mp4` (use local copies of `inputs/turntables/gemini-bald-bust.mp4` and `inputs/turntables/gemini-full-body-with-hair.mp4` with those names), install Python Pillow, NumPy, SciPy,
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
