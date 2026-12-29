# Q9/e23 — Hair LOD: preserve the real features, not every triangle equally

**Matched useful local allocation; physical rejection.** Actual original CC0 [Akane1.0](https://booth.pm/ja/items/8861598) native VRM by minto_akayama, 10,945T native hair material including two exact unchanged dog-ear masses (1,056T). Candidate A proportional endpoint QEM and B feature-prioritized endpoint QEM both 8,001T /5,881V, true eligible hair 9,889→6,945T. Same common topology/link/area/UV seam/normal/skin/morph/attachment guard. B reallocates triangles to actual source-visible foreground/layer edges and qualified native tip/curvature/skin feature points; no universal semantic hair-lock inference. Both absolute6/7, B comparative4/6. Real 30 held view/state combinations: actual feature RMS improves16.9%, tip68.7%, worst mass41.8%, held source appearance/UV color slightly better; whole mass macro RMS worsens slightly. Original source already has layered physical contacts; both introduce new strict original-source face pairs despite lower raw counts. No native physical or whole role promotion. See experiment.ipynb, actual CC0 analysis wire/atlas boards, and aggregate quantitative result.

Source original geometry is explicitly allowed input to native LOD, not reconstruction from hidden data. Output native candidate all source rest attributes, exact skin, actual joint control poses, source nonhair scene, 23 inherited morph slots and all seams preserved. Compact logical hair vertex/index bytes543,108→377,342. Full original native clone retains existing shared buffers for unaffected native parts and grows slightly; no claim full-asset package shrink. Stock Three.js loader checks geometry/skin/finite native attributes with dummy texture decoder. Actual held color figure uses genuine original native UV atlas sampling. No MToon/full engine appearance or VRM spring simulation claim; no original source animation clip. Only original algorithms, aggregate metrics and source CC0 rendered analysis figures shared. No original/derived raw geometry, texture, source attribute arrays/candidate GLBs or exact private face-pair maps distributed.

## Reproduce privately (no additional fitted variant)
Source and toolkit separately acquired exact. Use private chmod700 source qualification scratch and separate experiment scratch, not public checkout; set ANIMAKE_REPO and ANIMAKE_AKANE_VRM to authorized exact paths; verify code/toolkit-source.sha256 in repo.

Copy code/source-qualification/* into the private qualification directory. Run python qualify.py, python anchors.py, python features.py. Set ANIMAKE_LOD_PRIVATE_QUALIFICATION to that output directory.

Copy other code/* and protocol.md plus evaluator-protocol-detail.md to a new private experiment folder. Derive source/algorithm lock with the actual private qualification hashes, then execute:

    Q="$ANIMAKE_LOD_PRIVATE_QUALIFICATION"
    sha256sum "$Q"/{qualification.json,anchor-qualification.json,feature-qualification.json,private-native-hair.npz,private-anchor-masks.npz,private-features.npz,qualify.py,anchors.py,features.py} > source-qualification.sha256
    sha256sum protocol.md reducer.py reduce-all.py source-qualification.sha256 > prereg.sha256
    sha256sum -c source-qualification.sha256
    python reduce-all.py
    python export.py
    sha256sum candidate-private/{A,B}-{selection,native-map}.npz candidate-private/{A,B}-native.glb candidate-private/{A,B}-all-paths.json reduction-result.json export-receipt.json prereg.sha256 > candidate-freeze.sha256
    sha256sum evaluate.py surface_metrics.py evaluator-protocol-detail.md > evaluator-freeze.sha256
    python evaluate.py
    python board.py
    python wire-board.py
    # Link matching installed repository node_modules into the scratch directory for stock native geometry tests:
    node stock-node.mjs

The saved historical qualification/candidate/evaluator artifact hashes in source-qualification.json and exact historical and relocatable source hashes in source-lineage.json distinguish original actual run from portable path-only adapters. No new reduction launched during public archiving. Actual reader uses only archived scalar outputs and actual CC0 analysis figures.
