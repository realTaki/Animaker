# Q10/e3 — Ink outlines from an enlarged shell on a whole character head

**Status:** protocol fixed, not yet run.

**Claim to test.** [`outlineShell`](../../../base/drawing/outline-shell.mjs) gives a closed ink line even at hard edges and colour seams. So far the zero gap is measured on small sample shapes with split corners.

**Inputs.** Willow's and Manju's exported heads with hair, eyes and lashes.

**Arms.** (1) each copy of a corner pushed along its own normal; (2) `outlineShell` with one width; (3) `outlineShell` with thinner lock tips; (4) an image-space outline from depth and normals.

**Measures.** From sixteen directions and three distances: breaks in the line along the true outline, line pixels in places that are not an outline, line width against the requested width, triangles added and draw time. Checked again after a head turn and after GLB reload.

**Fails if** arm 2 leaves any visible break at a split corner, or adds more false ink around eyes, lips or lock tips than arm 1.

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
