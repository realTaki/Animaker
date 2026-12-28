# Q9/e3 — Cloth panels between two border lines on a real garment

**Status:** completed on two panels. The claim **holds with one correction made after the first run**: the arms must be in the `avoid` list. As we first set it up, without them, the coat panel cut into the upper arm and failed.

**Also open.** Main registered a further role study of this question on 2026-12-28 (active; actual role study assigned, protocol/source being frozen; no measured result yet). It is separate from the run below.

**Claim to test.** [`edgeSheet`](../../../base/garments/edge-sheet.mjs) builds a usable loose panel from its two border lines. So far one sample panel was checked: closed, 6 mm clear of the body at rest.

**Inputs.** One Pilot coat panel and one Willow skirt or cape panel, with the existing hand-made versions in `tasks/pilot/cloth/` and `tasks/willow/cloth/` as reference builds and the registered body sheets as drawings.

**Arms.** (1) the existing hand-made panel; (2) `edgeSheet` from the same two borders without folds; (3) `edgeSheet` with folds.

**Measures.** Outline error against the sheet at front, side and back; body clearance and strict crossings at rest and in a crouch, raised arms and a step; triangles; number of values a person had to set; clean-solid report of the reloaded GLB.

**Fails if** the panel misses the outline by more than arm 1 plus 0.5% of figure height, crosses the body at rest, or needs more hand-set values than arm 1. Crossings that appear only in motion are reported as a limit, since the tool does not simulate cloth.

## Result

![Hand-made panels and sheets against the drawing's outline in red](comparison.png)

| Panel | Arm | Outline error, front / side / back | Mean | Crosses the body at rest | Clearance | Triangles | Hand-set values | Clean solid |
|---|---|---|---|---|---|---|---|---|
| Pilot coat | 1 hand-made | 2.0 / 1.8 / 2.3% | **2.00%** | no | 7.0 mm | 9,586 | 227 | no |
| | 2 `edgeSheet` | 0.4 / 1.6 / 4.2% | **2.10%** | no | 6.2 mm | 2,096 | 59 | yes |
| | 3 with folds | 0.4 / 1.7 / 4.2% | **2.11%** | no | 6.3 mm | 2,096 | 61 | yes |
| | *2 without arm capsules* | 0.4 / 1.6 / 4.2% | 2.10% | **yes, 30** | 0 | 2,096 | 59 | yes |
| Willow cape | 1 hand-made | 2.3 / 3.2 / 3.4% | **2.97%** | **yes, 218** | 0 | 4,748 | 81 | yes |
| | 2 `edgeSheet` | 0.9 / 3.9 / 1.3% | **2.04%** | no | 15.3 mm | 2,096 | 47 | no, 12 self crossings |
| | 3 with folds | 1.1 / 3.9 / 1.2% | **2.09%** | no | 15.1 mm | 2,096 | 49 | no, 12 self crossings |
| | *2 without arm capsules* | 0.9 / 3.9 / 1.3% | 2.04% | no | 15.1 mm | 2,096 | 47 | yes |

- **It fits the drawing better than the hand-made panel from the front, and worse from one other view.** One bulge in one direction can match one outline well. The coat then falls 4.2% short at the back, the cape 3.9% at the side. The mean stays within the allowed 0.5%.
- **The match is flattered.** A program searched the bulge and its direction against this same drawing; the hand-made panels were made against other pictures too. Read it as "can be as close", not "is better".
- **Fewer numbers to set:** 59 against 227, and 47 against 81. This leaves out the body capsules, which our script measured from the skeleton. Typing them by hand would add 70 numbers for Pilot and 56 for Willow, and then the cape would need more than the hand-made one.
- **`avoid` works, but only for what is listed**, and it can dent the sheet: on the cape the short stump of the upper arm pushed out a small bump with 12 self crossings.
- **What is lost is style.** Two borders cannot say what the hem does between them. The cape's hanging corners become a straight hem, and three even folds do not look like the hand-made ones.
- **Motion.** Crouch, raised arms and a step with the other leg behind caused no crossing in arms 2 and 3. When the leg under the panel swings back it goes through the cloth in every arm, hand-made too (543 crossings against 493 and 544 for the coat; 1,302 against 1,079 and 1,111 for the cape). That is the missing simulation.
- **More borders help the shape but not cleanly.** Two sheets side by side lowered the mean error to 1.8% and 1.2%. Neighbouring sheets share a border but not a rim, so they cut into each other along the seam (147 and 262 self crossings), and the inner border has to be drawn with care: some splits crossed the body again.

**Practical rule.** Good for a first loose panel that wraps up to half the body: draw both borders, list trunk, legs **and arms** in `avoid`, and check the side you did not fit. Split a wide panel at the side seam when that view matters, then weld the seam. Shape the hem and the folds afterwards by hand.

**Limits and corrections.** Two panels, two uncalibrated AI sheets; only the skirt part between hands and hem is scored. After the first run we changed three things: the reader took Pilot's first two grid rows in the wrong order, which gave a wrong lower border (a bug, fixed); the arm capsules were added and the row without them kept in the table; and the step is now shown with either leg behind. The limits for passing were not changed.

## Run

```bash
npm run willow:export && npm run pilot:export     # Pilot needs Node 24 to match its accepted file
python researches/Q9/e3/run.py                    # about seven minutes on two CPU cores, nearly all of it the search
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
