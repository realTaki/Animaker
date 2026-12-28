# Q2/e13 follow-up — repair the oral cap winding defect, no refit

The original e13 experiment stays frozen and art-rejected. Independent direct standard GLB inspection found that upper teeth, lower teeth and tongue were closed **undirected** components but not consistently oriented: the ellipsoid cap fans traversed their shared ring edges in the same direction as side faces. The issue affected both A+ and B because they use the same constructor. This narrow correction does not reclassify the original results, source/pose comparison or visual images.

`anatomy-cap-winding.patch` reverses the two cap fan orders, a one-line source change. Original anatomy.py SHA1895a6a7bdd68b2b4099472b50709f30a8f8f096eaa3e2353b682cb94b8128dd; corrected SHA17d851fce2f052c86ff1b3e74716927348c78f0ec2570de64a1182460c3ecf5d. All positions and position morphs preserved exactly. This repairs inconsistent winding, not the bead-like tooth design, visibility or unsatisfactory head likeness.

| Actual direct standard GLB | A+ | B |
|---|---|---|
| Original GLB SHA256 | a4bf2adc0c1a60b170662bfded18253154a91bb38e3fbf0a91707e722af303ba | 5d2194ba3e235759cd160bf95c5d1cf03f1a4d6d9d6746198646db43b24b4610 |
| Follow-up GLB SHA256 | c585e052317ab785e59d3c160040d5f705da32b357ecd49c230721d67c3bff70 | 7912245860f82e8e53606cd9d1b0dca237e905ebdca4b8eb59a8d230bf3080a8 |
| Actual changed triangle row winding (upper/lower/tongue) | 96/96/24 | 96/96/24 |
| Actual same-directed shared edges after fix | 0 | 0 |
| Closed oriented Euler2 oral components | 13 | 13 |
| Actual changed accessor arrays / total | 10/1442 | 12/131 |
| Actual changed BIN bytes | 3251 | 7094 |

Only the actual three oral index arrays, derived rest NORMAL and affected NORMAL morph data are allowed to change. All original POSITION and POSITION morph arrays, remaining index/UV/color/normals, image bytes, node/mesh/material/texture/skin/animation/scene definitions and all other BIN bytes are exact. Every affected triangle has identical unordered vertices; only specified cap rows are reversed. All 13 affected actual components (six teeth per row, one tongue) have positive signed volumes and no degenerate triangles in each of the 18 original actual sampled weight states. `winding-readback.py` and `winding-readback.json` contain the direct binary measurement; no abstract ellipsoid-only substitution.

Both actual prior crossing/pose audit receipts were reproduced for all 18 states, with every recorded numeric and structural value exact except subject GLB SHA. B actual strict/degenerate/front reversal zero at all18 sampled states, A+ actual original structural eye/skin 620–704 contacts unchanged, no altered oral crossing. The scope is discrete strict noncoplanar checks, not guaranteed continuous swept clearance. Source/pigment/pose geometry identical means the prior original visual rejection remains valid, but no new ordinary rendering was performed and the original boards must remain labeled as pre-fix.

## Exact actual replay

First produce **existing** original e13 candidate pair and audit receipts with its original source; no role-fit optimization. The old A+ full SHA is above (the initial handoff contained a typographical shortened hash in its README/replay contract). Then run:

```sh
python replay-correction.py --repo /actual/animake \
  --primary-run /existing/actual/e13-run --primary-source /actual/animake/researches/Q2/e13 \
  --prior-r3 /existing/actual/rear3 --historical-a /existing/actual/baseline.glb --check-only
# Remove --check-only to reproduce into new child directory oral-winding-followup.
```

The correction adapter validates exact source and all prior input hashes, copies the existing original source into a new child run only, applies the one-line cap change, generates both standard GLB models, audits all actual poses, and compares both predecessor audit receipts. Preflight has been checked against the exact existing source and models; the same corrected code regenerated both exact actual GLBs and both full direct audit outputs. No output raw GLB/NPZ or duplicate board is included in this follow-up package. Preserve original e13 figures, code/protocol/receipt history; append follow-up findings within the same current notebook. No hair or additional modeling experiment.
