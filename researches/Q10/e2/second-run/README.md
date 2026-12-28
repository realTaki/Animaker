# Q10/e2 — Smooth lighting normals on real faces

**Status:** protocol fixed, not yet run.

**Claim to test.** Lighting a face as if it were a smooth egg ([`softNormals`](../../../../base/drawing/soft-normals.mjs)) removes stains from two-tone shading without losing the shape. So far measured on one bumpy test face (worst case from four light and shadow patches to two).

**Inputs.** Bare Willow and Manju heads from this repository. A sample head with known authored normals may be added as a reference.

**Arms.** (1) geometric normals; (2) `softNormals` at its default strength; (3) at half strength; (4) plain Laplacian smoothing of the normals. Geometry, light and cameras are the same.

**Measures.** Over a sweep of light directions and eight cameras: number of separate shadow patches on the face, length of the light and shadow border, largest jump of the border for a 5° light step, and whether the nose and jaw shadow is still there. Blind preference between renders. Normals are read from the reloaded GLB.

**Fails if** arm 2 does not reduce stray patches on both heads, removes the nose shadow at every light direction, or is no better than arm 4. [e1](../../e1/README.md) covers painted, fixed shade and is not repeated here.

## Details fixed before the first run

- **Heads.** Willow's `Explicit low polygon head` and Manju's `semantic_063_head`, read from `npm run willow:export` and `npm run manju:export`.
- **Egg.** Centre and radii are half the extent of the head above the chin, ears left out. Nothing is tuned by eye.
- **Mask.** As the skill advises, ears and neck keep their real normals; the mask fades over 7% of head height at the chin line. The same mask is used in every arm. "Default strength" is 1 everywhere else, which includes the nose.
- **Arm 4** is run with 10, 30, 100 and 300 averaging steps over the welded mesh, because one strength could be an unfair opponent.
- **Arm 5, added before any result:** arm 2, but the nose keeps its real normals, because the comment in the code recommends that. It does not take part in the verdict on the claim.
- **Light.** 72 directions round the head (every 5°) at 0°, 30° and 60° above the horizon; eight level cameras 45° apart. A pixel is lit when normal · light > 0.
- **Patch.** A connected light or dark area on the face of at least 1% × 1% of head height. One dark and one light area are normal; every further one is stray.
- **Nose shadow.** In the front view, dark pixels on the side of the nose that faces away from the light, while the cheek beyond them in the same row is lit.
- **Jaw shadow.** Dark share of the area between the chin and 15% of head height below it, for the front and both 45° cameras, with the light in front and 30° or 60° up.
- **"No better than arm 4"** means: at some number of steps, arm 4 has no more stray patches than arm 2, no larger mean jump, and a nose shadow in at least as many light directions.
- **Preference.** One AI judge (the agent that wrote this test) ranks unlabelled pictures in shuffled order and writes the ranking down before the key is opened and before any number is printed. This is not a human preference.
