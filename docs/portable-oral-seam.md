# One moving mouth on the editable Pilot head

The original front and oblique drawings concentrate the resting lip ink into
two short marks. They describe a single mouth. Building a left/right pair of
mouths or painting the full contact line onto a stationary second mesh makes
the neutral graphic conflict with physical opening or head rotation.

The final editable head uses a stationary local cage edit. Seven connected
rings turn from the outer skin into the real oral cavity. In the neutral
shape, the lips come closer together. The open target uses the uncompressed
surface: applying the full lower-lip motion to the compressed rest alone
caused 30 strict triangle-pair crossings at weight 1 in a rejected trial.
The ring phase and rest-space horizontal location drive the lip pigment,
which is carried by the head's actual vertex colours and the native
`Lips_part` morph. No detached rest pen is exported with this head.

## Reproduce

```sh
npm test
npm run build
npm run export:cage
python -m reference.pilot.calibration.verify_oral_motion dist/anime-pilot-quad.glb --samples 13
python -m reference.pilot.calibration.score_authored_mouth ORIGINAL_TURNAROUND.webp BASELINE_PNG_DIR CANDIDATE_PNG_DIR
```

The final command reads external artwork and ordinary captured image inputs.
It keeps one fixed registration across candidates and reports all visible dark
components within a small predeclared mouth window. At profile, the external
silhouette also enters the window: an object-outline component is not a
measured detached lip stroke. The drawing remains outside the repository.

### R194: single moving, pigmented oral surface

In the original, the two frontal marks were 14 and 17 px wide in this
412-px-head protocol. R191 instead had one 31-px stroke. R194 has two 15-px
marks. At 26°, source 9/16 px versus R194 10/17 px; their centres remain
nasal relative to the original. The model's profile mark is still too close
to the face outline.

The previous rigid ink primitive strictly crossed the actual skinned surface
in 200 triangle pairs at rest and 63 fully open. It was removed, not hidden.
The final GLB's ring-4 projected area increases 7.53 → 37.34 → 67.15 mm² at
weights 0, .5, 1. Head/eye/ear/hair and rig topology stay in place. The
ordinary asset retains all 29 body clips. The source-only release contains
neither reference media nor exported models.

### R195: correct the depth and pigment of the cavity

A modest stationary commissure sweep and explicit colouring of the inner floor
retain the R194 front and oblique contact. At full opening, the bright fleck
on the lower interior in a standard glTF renderer is replaced by a connected
dark, warm cavity. The ring's neutral sagittal range is 7.37 mm (previously
5.33 mm); its frontal projected area, opening height and timing remain
unchanged. Sixteen equal steps plus endpoints (17 samples) are tested. On the
2,960 potentially affected faces versus the whole head no strictly crossing
pair was found, and there were no newly degenerate or inverted faces. The
profile corner still reaches too little into the cheek relative to the artist
drawing. Do not infer study-to-study agreement from a single drawing, or
mistake a change in mouth colour for a further whole-face improvement.
