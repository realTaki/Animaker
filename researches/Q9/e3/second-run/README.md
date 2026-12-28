# Q9/e3, second run — Cloth panels between two border lines

**Status:** completed on two panels. The claim **fails as registered**, in agreement with the [first run](../README.md). An earlier version of this page said it holds. That was wrong: our script had misread the drawings (see Corrections).

**Claim to test.** [`edgeSheet`](../../../../base/garments/edge-sheet.mjs) builds a usable loose panel from its two border lines. So far one sample panel was checked: closed, 6 mm clear of the body at rest.

**Inputs.** One Pilot coat panel and one Willow cape panel, with the existing hand-made versions in `tasks/pilot/cloth/` and `tasks/willow/cloth/` as reference builds and the registered body sheets as drawings. Both are the same panels as in the first run.

**Arms.** (1) the existing hand-made panel; (2) `edgeSheet` from the same two borders without folds; (3) `edgeSheet` with folds.

**Measures.** Outline error against the sheet at front, side and back; body clearance and strict crossings at rest and in a crouch, raised arms and a step; triangles; number of values a person had to set; clean-solid report of the reloaded GLB.

**Fails if** the panel misses the outline by more than arm 1 plus 0.5% of figure height, crosses the body at rest, or needs more hand-set values than arm 1. Crossings that appear only in motion are reported as a limit, since the tool does not simulate cloth.

## Result

![Hand-made panels and sheets against the drawing's outline in red](comparison.png)

| Panel | Arm | Outline error, front / side / back | Mean | Triangle pairs crossing the body at rest | Self crossings | Triangles | Hand-set values |
|---|---|---|---|---|---|---|---|
| Pilot coat | 1 hand-made | 3.3 / 1.2 / 2.5% | **2.35%** | 0 | 20 | 9,586 | 227 |
| | 2 `edgeSheet` | 5.5 / 0.9 / 4.6% | **3.67%, too far** | 0 | 0 | 2,096 | 59 |
| | 3 with folds | 5.5 / 1.0 / 4.6% | **3.69%, too far** | 0 | 0 | 2,096 | 61 |
| Willow cape | 1 hand-made | 0.8 / 1.8 / 1.3% | **1.27%** | 218 | 0 | 4,748 | 81 |
| | 2 `edgeSheet` | 1.0 / 2.5 / 1.2% | **1.56%** | **52, not allowed** | 62 | 2,096 | 47 |
| | 3 with folds | 1.1 / 2.5 / 1.3% | **1.61%** | **52, not allowed** | 64 | 2,096 | 49 |

- **Each panel fails for its own reason.** The coat is too narrow from the front and the back. The cape comes close enough to the drawing but runs into the shoulder; the hand-made cape does so too, and worse.
- **`avoid` also moves the border lines themselves**, by up to 22 mm on the coat here and up to 99 mm with the first run's capsules. A neighbouring panel or trim then no longer meets the sheet. The tool does not report this, so measure it.
- **It is not only a matter of tuning.** Of 157 settings of bulge and direction, three pass the registered limits on the coat and four on the cape. All seven push the cloth through itself: 318 to 379 crossings on the coat, 8 to 20 on the cape. None gives a clean panel.
- **What still holds:** fewer numbers to set (59 against 227, 47 against 81; body capsules not counted), closed solids, and no body crossing on the coat, as long as the capsules fit the body.
- **More borders fix the outline, not the cloth.** Two sheets side by side bring the mean to 1.3% and 1.1%, but cross the body (216 and 204) and each other.
- **Motion.** When the leg under the panel swings back it goes through the cloth in every arm, hand-made too (394 to 543 on the coat, 764 to 1,302 on the cape).

**Practical rule.** For a panel that wraps half the body, support the inside of the surface with extra lines or a curved section, and check seams and contacts as a separate step. One more line improves the outline here, but not the contacts, so it is a direction to try and not a tested recipe. Narrow, nearly flat panels are untested in both runs.

## Why the two runs disagreed

[compare.py](compare.py) swaps one input at a time and measures every sheet both ways ([compare.json](compare.json)). It rebuilds the first run closely: 2,374 self crossings on the cape (the same number) and 4,829 on the coat (4,942 there), and 10.0 and 26.6 px at side and back (10.9 and 27.1 there). It was written after both results were known, so it explains them and is no new test.

| Difference | First run | This run | Effect, measured by swapping |
|---|---|---|---|
| **Reading the drawing** | edges picked by eye, refined in the picture | automatic mask | **The main cause.** Our mask lost the white front of Pilot's coat on grey paper and Willow's pale hair on cream paper. The coat was compared with the wrong, inner edge, about 4% of figure height too narrow, and Willow's scale was 9% off. Corrected, our own test fails too |
| **Bulge** | none, straight between the borders | searched against the drawing | Large on the cape: 26.6 to 18.6 px in the first run's measure, which brings it inside that run's limit of 19.4. Almost none on the coat: 10.0 to 9.8 px, limit 8.4 |
| **Body capsules** | radius from every nearby point, clothes and hands included (arms 13 to 15 cm, shins 17 cm) | measured on limbs and trunk (arms 3 to 4 cm, shins 6 to 9 cm) | Nearly all of the first run's self crossings, and it is the **arm** capsules: with the first run's own axes and only the arm radii made smaller, the same sheets have 0 and 86 instead of 4,829 and 2,374. Smaller legs alone change nothing (4,829 and 2,338). Without any capsules there are none, but the cloth cuts the body |
| **Border lines** | inner face, every row | outer face, thinned to 3 mm | Small: 11.5 against 11.0 px, and 18.7 against 18.1 px |
| **What is measured** | the panel alone, 7 or 8 rows per view | the whole figure's edge, 200 rows | Same order of the arms once the drawing is read correctly |
| **Pass mark** | side and back only, no self crossing | mean of three views, self crossings only reported | The first run's mark is the stricter and better one. By side and back alone our coat would have failed even with the wrong reading (2.9 against 2.0%, limit 2.5) |

Choosing the bulge from the front picture alone gives nearly the same panels (11.1 and 18.6 px at side and back), so the search on all three views did not flatter the result much. The wrong reading did.

## Corrections

- **Outline reader (this page's earlier verdict).** Found when the first run on main contradicted us. The mask now takes the paper's colour and grain from the edge of each picture, and we checked it by eye against both sheets; a second reviewer (Dot) ran it separately and agreed. The picture below shows what it reads, with the scored rows in green. The old numbers were 2.00 and 2.10% (coat) and 2.97 and 2.04% (cape). The registered limits, arms and search are unchanged.
- **After our first run:** the reader took Pilot's first two grid rows in the wrong order (a bug, fixed); the arm capsules were added; the step is shown with either leg behind. The arm capsules do not decide the corrected verdict: without them the coat fails the outline just the same, and the cape crosses the body 244 times instead of 52.

![What the reader takes as the outline: red, and green where it is scored](drawn-outlines.jpg)

**Limits.** Two panels, two uncalibrated AI sheets; only the skirt part between hands and hem is scored. The registered search for the bulge can stop early, which is why the 157 settings were tried as well.

## Run

```bash
npm run willow:export && npm run pilot:export     # Pilot needs Node 24 to match its accepted file
python researches/Q9/e3/second-run/run.py         # about seven minutes on two CPU cores, nearly all of it the search
python researches/Q9/e3/second-run/compare.py     # about one minute; needs the first run's files in ../results
```

Inputs (SHA-256 starts): Willow `7782b5e7c4d2c4e8`, Pilot `5877e769d1076a95`. All numbers: [result.json](result.json).

## Details fixed before the first run

- **Panels.** The left half of Pilot's coat body, from the front edge to the middle of the back, and Willow's `Open mantle panel r`, from the front edge to the back slit. Both wrap about half the body, so the straight line between the two borders runs through it.
- **Borders.** Taken from the hand-made panel itself and thinned to the fewest points within 3 mm. Both arms therefore share the same edges.
- **The one free shape.** `edgeSheet` has a single `bulge` and a single `outward` direction. Both are searched by a program for the smallest outline error against the drawing. That is the best the tool can do, so it favours arms 2 and 3.
- **Body.** Capsules for pelvis, trunk, thigh and shin run along the character's own bones; their radii are measured on the body mesh and not set by hand. Gap 6 mm (the default).
- **Folds.** Arm 2 has depth 0. Arm 3 uses the defaults (3 folds, 15 mm). Both use the default grid of 24 by 20.
- **Outline.** Both sheets are uncalibrated. Scale comes from crown to sole and sideways position from the boots, never from the cloth. In every row between the hands and the lowest hem of the drawing, the outer edge of the figure on the panel's side is compared; the error is the mean distance in percent of figure height. The rest of the figure is identical in all arms. Willow has no left view, so her right side is used, which is also free of the sword.
- **Motion.** The new sheets take their bone weights from the same place (share across, share down) of the hand-made panel. Crouch: hips 80°, knees 100°. Step: one hip 30° forward, the other 25° back with the knee at 30°. Raised arms: upper arms turned 80° up. The skirt's own swing bones stay still, as there is no simulation.
- **Crossings** are strict triangle crossings between the panel and the body with everything worn under the coat.
- **Hand-set values** are counted in the source: every number that shapes this panel in arm 1, against border coordinates and options in arms 2 and 3. Values found by a program are listed separately.
- **Extra, not part of the verdict:** the same panel split into two, three and four `edgeSheet`s with extra border lines taken from the hand-made panel, to see how many borders a wrapping garment needs.
