# Fixed distal long-lock collar correction (R84b)

The four long side lock surfaces (`left long lock`, `left inward curl`,
`right long lock`, `right stray`) were intersecting the actual front sailor
collar. The existing posterior/cloth and critical anterior-face tests did
not cover that part of the garment. In the previous neutral R77 model, the
ordinary visible hair was cut at the collar, with a detached lower patch.

`front-lock-distal-section-edits.json` is a small, explicit, ordered role edit
on the fixed 12-point ribbon sections of the exact R77 body of each lock. It
stores transverse scale and fixed anatomical x/z displacements, not a new
video-facing generator, camera projection, or copied source imagery. The
upper points with y >= 0.10, root caps, indices, all y coordinates, and UVs
remain unchanged. The section offsets were derived against the actual
uniform front surface and adjacent physical ribbons. Already-clear pointed
ends do not inherit an unnecessarily large anterior displacement. The
fingerprints validate the precise baseline Float32 positions and ordered
triangle indices before applying these four local edits. They are fast
compatibility checks, not cryptographic authorization. A changed baseline
requires a fresh measurement and collision audit. `--front-lock-shape`
selects the optional role variant only on the frozen R77 option chain.

## Measured limits

* In the true ordinary GLB neutral crossing gate, all four edited ribbons
  versus the complete 73-ribbon/actual skin/13-physical-garment assembly:
  2,590 -> 1,530 strict selected pairs; 1,139 removed, 79 new.
* Full static physical front cloth contact in the selected four: 726 -> 0.
* Sibling pairs: 642 -> 308. With triangle-pair mean Y bands, free distal
  y < -0.01 is 361 -> 0; existing upper y >= 0.10 is 213 -> 213 with exact
  identifiers. **Free transition** -0.01 <= y < 0.10 is 68 -> 95, including
  79 new identifiers (48 left, 31 right) between the same two existing
  sibling partners. This is real residual transition contact, not scalp-root
  embedding, and the scope must not be described as all-hair clearance.
* Six changed actual derived outlines/pen meshes remain attached to their
  parent within 0.002501 H and individually have zero strict self-crossings.
  Their real garment contacts are 761 -> 0. In all nine actual head weight
  states the existing 58 derived head-crossing pairs remain exact by ID
  (0 newly introduced or removed); this is not decoration/head clearance.
* The four changed physical meshes retain zero strict self-crossings and no
  measured relative face flips or degeneracies; the existing head geometry,
  all four expression targets, actual garments and animations are unchanged.
  At nine specified true standard-asset facial weight combinations the four
  lock surfaces do not cross the full head. This verifies sampled head morphs; cloth/hair dynamics remain separate.
* In the original predeclared common-pose private source camera fit (six) and
  held-out (three), the actual visible physical hair ID components extending
  from above y=260 reach 43–52 pixels lower for all 16 measurable side/view
  combinations in a 520px frame (mean 47px). Two far sides are occluded and
  not scored. This measures the model's genuine visible connection, not
  reference segmentation accuracy. The actual source/old/new render board
  visually shows the repaired collar interruption; side tips remain more
  pointed and the source has finer, smoother curling strands.

## Reproduction

In a clean checkout, use the exact same flag chain for the old and new
ordinary paths, with the new path alone adding `--front-lock-shape`.

```sh
flags='--ear-retopo --face-balanced --eye-sculpt --eye-faceted --eye-ink --ear-lobe=rim --ear-ink-topology --layered-hair --fringe=observed67 --fringe-flow=groom-safe --crown-form=observed75 --fringe-taper=shifted --glint-study=satin --cheek-fit --jaw-fit --neck-tone=short --jaw-ink'
node scratch/manju/tools/manju/check-layered-hair.mjs /tmp/manju-old-audit $flags
node scratch/manju/tools/manju/check-layered-hair.mjs /tmp/manju-new-audit $flags --front-lock-shape
node scratch/manju/tools/manju/check-front-lock-section-edit.mjs /tmp/manju-old-audit /tmp/manju-new-audit
node scratch/manju/tools/manju/export-semantic-morph.mjs /tmp/manju-old-glb $flags
node scratch/manju/tools/manju/export-semantic-morph.mjs /tmp/manju-new-glb $flags --front-lock-shape
python scratch/manju/tools/manju/check-front-lock-shape.py /tmp/manju-old-glb/semantic-rig.glb /tmp/manju-new-glb/semantic-rig.glb /tmp/manju-old-audit /tmp/manju-new-audit /tmp/manju-lock-gate.json
```

The same role study renderer uses `STUDY_FRONT_LOCK_SHAPE=collar-clear` in
addition to the frozen R77 source options. Use the common source-camera
registration and verify the browser geometry receipt before taking pictures.
The actual candidate receipt is
`cd91fcce3a76d62546f8b1e700f6aa710fba4285048ed279c9296abcf8b9f2cc` for the
ordered head and 73 indexed physical hair meshes; private source images and
video are not included. The ordinary candidate SHA-256 is
`cc8a11fc2b951e2148908cc4c15c6551d6f413731307b4e360fba41ad09f66dc` (8,419,404 bytes). Rendering and ordinary GLB color/material output
remain fixed geometry, not view-dependent patches.
