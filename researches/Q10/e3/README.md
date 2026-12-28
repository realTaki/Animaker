# Q10/e3 — Ink outlines from an enlarged shell on a whole character head

**Status:** planned. No result yet.

**Claim to test.** [`outlineShell`](../../../base/drawing/outline-shell.mjs) gives a closed ink line even at hard edges and colour seams. So far the zero gap is measured on small sample shapes with split corners.

**Inputs.** Willow's and Manju's exported heads with hair, eyes and lashes.

**Arms.** (1) each copy of a corner pushed along its own normal; (2) `outlineShell` with one width; (3) `outlineShell` with thinner lock tips; (4) an image-space outline from depth and normals.

**Measures.** From sixteen directions and three distances: breaks in the line along the true outline, line pixels in places that are not an outline, line width against the requested width, triangles added and draw time. Checked again after a head turn and after GLB reload.

**Fails if** arm 2 leaves any visible break at a split corner, or adds more false ink around eyes, lips or lock tips than arm 1.
