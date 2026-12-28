# Q10/e2 — Smooth lighting normals on actual Willow and Manju faces
[Read the executed experiment notebook](experiment.ipynb). **Measured default: rejected (7/8 predefined numeric gates).** Two-role controlled normal-only diagnostic; current heads remain works in progress. The experiment compares geometric-area-weighted normals, the original softNormals ellipsoid default and half strength, and four-iteration ordinary Laplacian smoothing under the same neck boundary mask. Every arm keeps the selected actual original skin, every other mesh, UV, topology, material, texture, and all original GLB bytes except the selected NORMAL buffer. The fixed diagnostic source images describe design appearance, not ground truth under these synthetic evaluation lights. The test measures direct normal-light graphic shading (not cast shadows or animated material). No new shape fits, training or role asset promotion.
## Results
- Willow stray patches (lower better) A geometric .3420 / B default .3368 / C half .2656 / D Laplacian .2951. The default narrowly reduces fragmentation relative to geometry but loses to ordinary Laplacian: the predeclared gate fails. Worst 5° light step changes .08652→.05183, while mixed nose relief events decline 90→42 (half 60, Laplacian 76; 360 observable conditions).
- Manju A .6545 / B .3872 / C .2552 / D .5122. The default improves this role's fragmentation, worst 5° change .05838→.04715, while mixed nose relief events decline 122→40 (half 68, Laplacian 117; 360 observable conditions).
- Half strength is a predeclared additional arm with lower mean stray count on both actual models. Its relief-loss and appearance tradeoff warrant independent future validation, not replacement of the rejected default or a claim of universally better materials.
- All eight actual derivative GLBs independently reloaded through standard Three.js 0.179.1 GLTFLoader and the actual loaded POSITION/index/NORMAL binary hashes match exact intended attributes. The raw readback also proves all non-normal GLB bytes unchanged.
- Prior Pilot normal-only bounded fit (separate role historical exploratory receipt) held direct shadow proxy .53356→.58282 but physical-cast proxy .54064→.54074; clipping coefficients at ±35° were common. This is context, not a matched arm or independent replication.
## Inputs
The external actual original authoring artifacts are pinned by source SHA256; no original raw meshes, model textures or source images distributed in this research entry.
- Willow continuous-head-current-wip.glb, SHA00f8b9b026306a58c9213d785501ead85c908a7e5132d33970f71772aac71ed1, skin 1074V1958T, actual current prior stock render and source design board.
- Manju m5-aperture.glb, SHAd39b6f855c4e2658aa1b8a0542943d2d94d65ee49579367c12beb6d60b6a8472, skin2707V5222T, actual source-observed aperture, provisional.
- Original operator base/drawing/soft-normals.mjs SHA ed7357deaca693c9336fe407eeaab647b53367f10bbd55593089fb36d1c23f73 (canonical main a8bdc468 at freeze). Known HJT author-normal reference not added because not locally available in this experiment.
- The figure also uses cropped existing ordinary source/model comparison boards; exact SHA and crop receipts in normal-field-comparison.provenance.json.
## Reproduce
From this study directory, explicit external paths. Python: NumPy, SciPy, Pillow, Node; optional actual standard-loader readback: local Three.js 0.179.1 + esbuild + stock Chromium, fresh isolated profile, no external browser.
    python -B experiment.py --willow "$WILLOW_GLB" --manju "$MANJU_GLB" --operator "$REPO/base/drawing/soft-normals.mjs" --out run-replay
    # Native loader proof: bundle loader_check.mjs with installed Three/esbuild, then
    # prepare_loader.py --run run-replay --bundle $BUNDLE --out $ISOLATED_HTML
    # Open the generated local HTML in a fresh loopback-only headless Chromium
    # and cdp_readback.mjs $FRESH_PROFILE file://$ISOLATED_HTML run-replay/native-loader-receipt.json.
    python -B make_board.py --willow_board "$WILLOW_BOARD" --manju_board "$MANJU_BOARD" --run run-replay --out board-replay.jpg
The result file contains all 4×576 observations per role and per-camera aggregate, no original geometry. Reproducible numerical records except wall timing. The board is a fixed illustrative subset, not a cherry-picked best angle.
## Modeling decision
Keep authored skin geometry, physical lighting/occlusion, and graphic shade appearance separate. Try partial proxy normals to reduce excessive fragmented shadows, but retain physical nose/jaw relief with region-aware controls and verify real multi-light/multi-angle conditions. A physically-cast shadow, movable-light response, and final art acceptance require separate direct evidence. Prefer a region-aware partial normal field before replacing the whole lighting-normal field. The independent anonymous preference review found Laplacian smoothing most readable for both heads in this direct-light diagnostic. See the scoped review below.

## Independent anonymous visual review

The blind reviewer compared all eight same-geometry boards (four fixed yaws per actual head, four fixed world lights on each), without seeing treatment labels, numeric results or source-design art. Decode the frozen [review](run/blind-review.json) using the [presealed key](run/blind-key.json) after the seal. All eight actual board SHA values match the [roster](run/blind-roster.json). Treat each board as the observation unit; split tied votes, and retain near-uniform-light abstentions for descriptive rows.

| Actual role | A geometric | B default | C half | D Laplacian |
|---|---:|---:|---:|---:|
| Willow | 0 | 0 | 1.5 | 2.5 |
| Manju | 0 | 0 | 0.5 | 3.5 |

The reviewer preferred D's continuous cheek/jaw and useful relief; C was competitive on some nose relief and remains a useful selectable control. B received zero board votes and often appeared flat. Informative row votes favor D in both cases and six near-uniform rows abstained. This supports the measured default rejection and region-aware comparison; this review concerns direct two-tone shadow readability, not source likeness, cast shadows, overall materials or whole-character art.
