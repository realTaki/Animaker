# Q10/e2 — Smooth lighting normals on real faces

**Status:** planned. No result yet.

**Claim to test.** Lighting a face as if it were a smooth egg ([`softNormals`](../../../base/drawing/soft-normals.mjs)) removes stains from two-tone shading without losing the shape. So far measured on one bumpy test face (worst case from four light and shadow patches to two).

**Inputs.** Bare Willow and Manju heads from this repository. A sample head with known authored normals may be added as a reference.

**Arms.** (1) geometric normals; (2) `softNormals` at its default strength; (3) at half strength; (4) plain Laplacian smoothing of the normals. Geometry, light and cameras are the same.

**Measures.** Over a sweep of light directions and eight cameras: number of separate shadow patches on the face, length of the light and shadow border, largest jump of the border for a 5° light step, and whether the nose and jaw shadow is still there. Blind preference between renders. Normals are read from the reloaded GLB.

**Fails if** arm 2 does not reduce stray patches on both heads, removes the nose shadow at every light direction, or is no better than arm 4. [e1](../e1/README.md) covers painted, fixed shade and is not repeated here.
