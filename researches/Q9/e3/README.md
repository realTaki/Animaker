# Q9/e3 — Cloth panels between two border lines on a real garment

**Status:** protocol fixed, not yet run.

**Claim to test.** [`edgeSheet`](../../../base/garments/edge-sheet.mjs) builds a usable loose panel from its two border lines. So far one sample panel was checked: closed, 6 mm clear of the body at rest.

**Inputs.** One Pilot coat panel and one Willow skirt or cape panel, with the existing hand-made versions in `tasks/pilot/cloth/` and `tasks/willow/cloth/` as reference builds and the registered body sheets as drawings.

**Arms.** (1) the existing hand-made panel; (2) `edgeSheet` from the same two borders without folds; (3) `edgeSheet` with folds.

**Measures.** Outline error against the sheet at front, side and back; body clearance and strict crossings at rest and in a crouch, raised arms and a step; triangles; number of values a person had to set; clean-solid report of the reloaded GLB.

**Fails if** the panel misses the outline by more than arm 1 plus 0.5% of figure height, crosses the body at rest, or needs more hand-set values than arm 1. Crossings that appear only in motion are reported as a limit, since the tool does not simulate cloth.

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
