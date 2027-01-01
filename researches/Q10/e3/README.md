# Q10/e3 — Ink outlines from an enlarged shell on a whole character head

[Read the executed experiment notebook](experiment.ipynb).

**Status:** completed on two heads. The claim **fails as registered**: `outlineShell` closes every torn corner, but the line on a whole head still breaks, for another reason.

**Claim to test.** [`outlineShell`](../../../base/drawing/outline-shell.mjs) gives a closed ink line even at hard edges and colour seams. So far the zero gap is measured on small sample shapes with split corners.

**Inputs.** Willow's and Manju's exported heads with hair, eyes and lashes.

**Arms.** (1) each copy of a corner pushed along its own normal; (2) `outlineShell` with one width; (3) `outlineShell` with thinner lock tips; (4) an image-space outline from depth and normals.

**Measures.** From sixteen directions and three distances: breaks in the line along the true outline, line pixels in places that are not an outline, line width against the requested width, triangles added and draw time. Checked again after a head turn and after GLB reload.

**Fails if** arm 2 leaves any visible break at a split corner, or adds more false ink around eyes, lips or lock tips than arm 1.

## Result

![Four kinds of ink on both characters](comparison.png)

Sixteen directions, line asked to be 2 pixels wide, all shells read back from the exported GLB.

| Head, height in pixels | Arm | Outline without ink | Breaks per picture | Breaks near split corners (16 pictures) | False ink, % of all ink |
|---|---|---|---|---|---|
| Willow, 400 | 1 own normals | 5.1% | 9.9 | 17 | 0.2 |
| | **2 `outlineShell`** | **4.9%** | 9.1 | **9** | 0.2 |
| | 4 image space | 0% | 0 | 0 | 9.6 |
| Willow, 200 | 1 / **2** / 4 | 5.2 / **4.8** / 0% | 12.9 / **11.6** / 0 | 30 / **14** / 0 | 0.1 / **0.0** / 4.6 |
| Willow, 80 | 1 / **2** / 4 | 7.2 / **7.0** / 0% | 14.6 / **14.1** / 0 | 36 / **26** / 0 | 0.0 / **0.0** / 0.2 |
| Willow, 200, head turned | 1 / **2** / 4 | 5.3 / **5.0** / 0% | 14.1 / **13.1** / 0 | 37 / **24** / 0 | 0.0 / **0.0** / 4.7 |
| Manju, 400 | 1 / **2** / 4 | 1.6 / **1.6** / 0% | 5.3 / **5.3** / 0 | 2 / **1** / 0 | 1.4 / **1.5** / 11.0 |
| Manju, 200 | 1 / **2** / 4 | 2.9 / **2.9** / 0% | 9.4 / **9.4** / 0 | 3 / **3** / 0 | 0.5 / **0.6** / 3.6 |
| Manju, 80 | 1 / **2** / 4 | 4.0 / **4.0** / 0% | 7.0 / **6.9** / 0 | 2 / **2** / 0 | 0.2 / **0.2** / 0.2 |

- **The corner fix itself works.** Pushing copies along their own normals tore 420 places on Willow and 110 on Manju, up to 2.2 line widths apart. With `outlineShell` no place is torn, also after the GLB round trip and the head turn.
- **It matters little on these heads.** Only 0.8% of Willow's places have split corners, nearly all on the curtain of hair behind the neck. Breaks near split corners fell from 127 to 79 over all pictures.
- **What still breaks the line is contact, not corners.** 90 to 100% of the bare outline has ink right behind it, hidden by a neighbouring part: cheek against ear, a lock leaving the scalp, hair lying on a shoulder. An enlarged shell cannot show a line where the next surface is closer than the line is wide. Arm 1 has the same gaps.
- **Why the verdict is "fails".** The rule said "any visible break at a split corner", and 79 runs lie within 3 pixels of one. None of them can be a tear, since no corner in that file is torn; they are contact gaps that happen to be nearby. The rule also said "more false ink than arm 1": arm 2 had 0.1 pixel more per picture around Manju's eyes and lock tips at one distance, and less at another. We keep the rule as it was written and report both.
- **Thin tips (arm 3)** change no count noticeably. They only look finer.
- **Line width:** median 2.0 to 2.1 pixels in arms 1 and 2 at all three distances, so `inkWidth` does its job. Arm 4 puts half of its line inside the figure, so only 1 pixel lies outside.
- **Image space (arm 4)** has no gaps by construction, since the true outline is read from the same depth picture. It pays with false ink: 5 to 11% of all its ink on large heads, including 49 pixels per picture around Manju's eyes.
- **Cost:** 129,300 extra triangles on Willow and 87,092 on Manju, about the same again as the parts they surround. Drawing took 1.6 to 1.7 times as long in our CPU rasterizer; no graphics card was measured.

**Practical rule.** Prefer a shared-corner shell where split normals cause a visible tear. Measure screen width, neighboring-part occlusion, false ink and added triangles; the two actual heads show small remaining contact gaps and occasional false-ink increases. At cheek/ear or hair/scalp contact, supplement the shell with an authored semantic line or a selective image-space pass, then inspect the optical details.

**Limits.** Two characters by the same workflow, both with few split corners; a hard-edged or heavily seamed model would show more of the benefit. Manju's file has no skeleton, so only Willow's head was turned. After the first run we added the measure "covered by a neighbour" and corrected the width measure, which had counted notches in the contour as zero width. No rule or threshold changed, and the counts of breaks and false ink stayed the same.

## Run

```bash
npm run willow:export && npm run manju:export
python researches/Q10/e3/run.py        # about three minutes on four CPU cores
```

Inputs (SHA-256 starts): Willow `7782b5e7c4d2c4e8`, Manju `bb2fb4fe3984f241`. All numbers: [result.json](result.json).

## Details fixed before the first run

- **What gets a shell.** Every head, ear, hair, eye-white, lash, brow and mouth part. The flat layers inside the eye (iris, pupil, highlights) do not, and neither do the ink strokes already drawn on both models, which are left out of the pictures altogether so they cannot be mistaken for the line under test.
- **File first.** All shells are written into a copy of the character's GLB with the same skin weights, the file is read back, and every picture is drawn from the reloaded file.
- **Cameras.** Sixteen level directions, 30° lens, head 400, 200 and 80 pixels high, drawn at double resolution. The line is asked to be 2 pixels wide at every distance (`inkWidth`).
- **Arm 3.** Width falls linearly to 15% over the last 15% of each hair piece, measured by distance from its lowest point.
- **Arm 4.** Ink where neighbouring pixels differ in depth by more than 1% of head height or in normal by more than 50°, widened to 2 pixels.
- **True outline.** Pixels where the plain model meets the background, or where depth jumps by at least 2% of head height. It must have ink within 2 pixels. A **break** is a run of outline pixels without ink at least 3 pixels long. A break counts as **at a split corner** when a visible place with several copies whose normals differ by more than 5° lies within 3 pixels.
- **False ink.** Visible ink more than 4 pixels from any depth jump above 0.5% of head height, reported in total and within 4% of head height of eye parts, lips and lock tips.
- **Head turn.** Willow's head bone is turned 30° sideways and 10° down, and all measures are repeated at the middle distance. Manju's file has no skeleton, so this part cannot be done on that head.
- **Draw time** is that of our own CPU rasterizer. No graphics card is measured.


## Actual selective visible-owner outline continuation

The original enlarged-shell study remains rejected. On fixed real opaque native Willow/Pilot, the [new actual native continuation](native-selective-outline-followup/outcome.md) compares generic A depth/normal edges with B equally dilated screen-space lines protecting actual visible optical/mouth/detail owners and retaining every strong physical depth/exterior edge. All9 locked technical gates pass over19 actual held static/clip/morph frames: false ink17649→7257, near optical/mouth zone333→3, exterior26346 and strong depth79008 pixels both100% retained, width1px unchanged. Willow unsupported blink toggles0→0 (stability, not improvement); both roles improve false ink, pooled−58.88%. Pilot combined Face mouth pigment has no independent owner. Actual geometry/texture unchanged; no alpha blend/mask, preference or whole-role art claim. [Single current reader](experiment.ipynb) preserves its original cells, [frozen protocol](native-selective-outline-followup/protocol.md), [portable source](native-selective-outline-followup/PORTABLE.md). Optional exact helper replay19/19 remains archived research source, not an activated default.


## Same-owner slope residual continuation

On the same 19 frozen native opaque Willow/Pilot cases, the [separate prospectively locked comparison](native-slope-residual-followup/outcome.md) reproduces B exactly and rejects C at 6/8. Plane-consistent direct depth pairs 22,806→132, but plane-inconsistent step proxy 4,540→4,406 and final owner-transition coverage 66.1693→65.0247%; exterior and direct cross-owner decisions remain exact. This is a conditional depth-edge diagnostic, not a new held acquisition, art verdict or accepted default. The original two results remain unchanged.
