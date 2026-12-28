# Q9/e3 — Cloth panels between two border lines on a real garment

**Status:** evidence ready. Actual cloth-panel source; independent owner geometry/visual readback complete.

**Claim to test.** [`edgeSheet`](../../../base/garments/edge-sheet.mjs) builds a usable loose panel from its two border lines. So far one sample panel was checked: closed, 6 mm clear of the body at rest.

**Inputs.** One Pilot coat panel and one Willow skirt or cape panel, with the existing hand-made versions in `tasks/pilot/cloth/` and `tasks/willow/cloth/` as reference builds and the registered body sheets as drawings.

**Arms.** (1) the existing hand-made panel; (2) `edgeSheet` from the same two borders without folds; (3) `edgeSheet` with folds.

**Measures.** Outline error against the sheet at front, side and back; body clearance and strict crossings at rest and in a crouch, raised arms and a step; triangles; number of values a person had to set; clean-solid report of the reloaded GLB.

**Fails if** the panel misses the outline by more than arm 1 plus 0.5% of figure height, crosses the body at rest, or needs more hand-set values than arm 1. Crossings that appear only in motion are reported as a limit, since the tool does not simulate cloth.
