# Q10/e2, second run — Smooth lighting normals on the finished heads

**Status:** completed on two heads. The claim **fails as registered**: the stains go, but the nose shadow goes with them.

**Why a second run.** Two agents ran this registered question on the same morning without knowing of each other. The [first run](../README.md) reached main first and is the main entry. It used bare work-in-progress heads and one light height; this one uses the exported Willow and Manju characters and three light heights. Protocol, code and data are independent.

| | First run | This run |
|---|---|---|
| Verdict on the default | rejected | rejected |
| Reason | on Willow, more stray patches than Laplacian smoothing | nose shadow gone at every light direction |
| Nose relief left at full strength | 42 of 90 views and lights (Willow), 40 of 122 (Manju) | 0 of 20 and 0 of 64 light directions |
| Preferred picture | Laplacian, by an independent blind reviewer | full strength, by the author's own blind ranking |

The nose numbers do not contradict each other: the first run counts any mixed light on the nose in eight views, this one counts only a real shadow beside the nose in the front view. For the preference, trust the first run more, because its reviewer had not written the test.

**Claim to test.** Lighting a face as if it were a smooth egg ([`softNormals`](../../../../base/drawing/soft-normals.mjs)) removes stains from two-tone shading without losing the shape. So far measured on one bumpy test face (worst case from four light and shadow patches to two).

**Inputs.** Bare Willow and Manju heads from this repository. A sample head with known authored normals may be added as a reference.

**Arms.** (1) geometric normals; (2) `softNormals` at its default strength; (3) at half strength; (4) plain Laplacian smoothing of the normals. Geometry, light and cameras are the same.

**Measures.** Over a sweep of light directions and eight cameras: number of separate shadow patches on the face, length of the light and shadow border, largest jump of the border for a 5° light step, and whether the nose and jaw shadow is still there. Blind preference between renders. Normals are read from the reloaded GLB.

**Fails if** arm 2 does not reduce stray patches on both heads, removes the nose shadow at every light direction, or is no better than arm 4. [e1](../../e1/README.md) covers painted, fixed shade and is not repeated here.

## Result

![Five kinds of normals on both heads](comparison.png)

1,728 two-tone pictures per arm and head (8 cameras, 216 light directions), drawn from the reloaded GLB. "Stray" counts light or dark patches beyond one of each.

| Head | Arm | Stray patches per picture | Border length, % of head height | Mean border jump per 5° | Directions with a nose shadow (of 108) |
|---|---|---|---|---|---|
| Willow | 1 geometric | 1.09 | 144 | 3.7% | 20 |
| | **2 `softNormals`** | **0.76** | 131 | 2.8% | **0** |
| | 3 half strength | 0.89 | 135 | 3.3% | 8 |
| | 4 Laplacian, 300 steps | 0.74 | 132 | 3.1% | 0 |
| | 5 nose kept | 0.91 | 135 | 2.8% | 4 |
| Manju | 1 geometric | 3.82 | 196 | 3.8% | 64 |
| | **2 `softNormals`** | **1.18** | 123 | 3.0% | **0** |
| | 3 half strength | 2.34 | 150 | 3.5% | 44 |
| | 4 Laplacian, 300 steps | 1.34 | 126 | 3.4% | 0 |
| | 5 nose kept | 1.42 | 129 | 3.0% | 10 |

- **Fewer stains: yes, on both heads.** Zero cannot be reached: the eye openings and the neck cut the face, so even a perfect egg shows 0.62 and 0.75 stray patches. Of what could be removed, `softNormals` removed about 70% on Willow and 85% on Manju.
- **Nose shadow: gone at every light direction.** This is what breaks the claim. An egg has no nose, so at full strength it cannot be otherwise.
- **Against Laplacian smoothing: ahead, but not by much.** No number of steps matched it on stray patches and jump together. At 300 steps smoothing came close, with slightly fewer patches on Willow, and it needs no egg and no mask. It also lost the nose shadow, already at 30 steps (10 on Manju).
- **Jaw shadow stays** in every arm (dark share within 0.02), because the neck keeps its real normals.
- **Keeping the nose (arm 5)** brings the shadow back in only 4 of 20 and 10 of 64 directions, and leaves a lit island on the nose when the light comes from the side (second and fourth row).
- **Preference** over eight scenes, best to worst mean place: arm 2 (1.4), arm 4 and arm 5 (2.6 each), half strength (3.6), geometric (4.8). Arm 5 came first in three front views and last in two side views. One AI judge, blind to the labels but the author of this test ([judge.json](judge.json)); not a human preference.

**Practical rule.** `softNormals` clears stains, most on a rough face like Manju's, but do not expect a nose shadow from it. Draw that shadow as a separate shape or in a face shadow map. Compare it with plain Laplacian smoothing first: that comes close without an egg or a mask, and the first run's reviewer liked it better.

**Limits.** Two heads by the same workflow, without hair. No cast shadows and no bias or ramp: a pixel is lit or not. The optional sample head with authored normals was not added. One reference line was added after the first run, to learn the lowest possible count ("floor" in [result.json](result.json)); no threshold was changed.

## Run

```bash
npm run willow:export && npm run manju:export
python researches/Q10/e2/second-run/run.py                 # about four minutes on four CPU cores
python researches/Q10/e2/second-run/run.py --blind DIR     # new shuffled pictures for a judge
```

Inputs (SHA-256 starts): Willow `7782b5e7c4d2c4e8`, Manju `bb2fb4fe3984f241`. [scene.py](../../e3/scene.py) reads, poses, edits and draws GLB files on the CPU with NumPy. Q10/e3, Q9/e2 and Q9/e3 use it too.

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
