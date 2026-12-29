# Q9/e40 — Native fixed-grid paired-wall diagonal choice
**Strict reject: 4/7.** Pose-aware selection B does not materially outperform the competent rest-only selector A on these actual paired mantle walls. Both retain all original native P/N/skin, rig, materials, animation and full-role mesh vertex positions and index budgets; only two mantle index buffers differ. Each shell stays 4748 triangles, 2652 native raw vertices and 2376 exact welded physical vertices, Euler2, oriented closed rim and same diagonal on both paired walls (opposite winding). A selects 490/637 alternate cells left/right; B 540/658, with 51/64 B cells abstaining because both diagonals are not admissible across the three development states. Original is the already matched diagonal, not an intentionally weak unmatched baseline.

| Six frozen held case observations | Original | A rest | B motion |
|---|---:|---:|---:|
| Within-cell hinge P95 (deg) | 11.230787 | 10.499487 | 10.485506 |
| Held wall-cell hinge >30° | 488 | 476 | 477 |
| Actual maximum hinge (deg) | 176.895777 | 176.895777 | 176.895777 |
| Triangle quality P05 | 0.403552 | 0.433387 | 0.429809 |
| Parametric source-surface departure P95 (mm) | 0 | 0.713393 | 0.701272 |
| Maximum parametric departure (mm) | 0 | 12.337077 | 12.337077 |
| Source-relative new nonpositive gap-facing wall cells | 0 | 0 | 0 |
| New self / between-shell stable cell pairs | 0/0 | 0/0 | 0/0 |
| New wall-cell x original fixed-context face occurrences | 0 | 452 | 457 |
| Raw self proper triangle-pair occurrences | 1611 | 1603 | 1610 |
| Raw fixed-context proper triangle-pair occurrences | 41980 | 41769 | 41885 |

Source already has 690 negative-facing wall-cell occurrences (1083 face occurrences), A679 (1072), B684 (1077). Native paired gap raw rest-local nominal1.8mm is not true posed wall clearance; unequal original global skin weights produce actual native rest gap range .337–6.732mm / .040–8.052mm. Both candidates preserve the source's entire vertex gap exactly; triangulation cannot correct this disparity. Original and candidate cell/wall identities are stable, but altered triangles within a cell are not exact triangle-pair correspondences. New original fixed-context face identities remain important even with declining inherited raw contact counts. G2 fails (B hinge P95 just 0.133% below A, >30° count increases 1); G5 fails on newly crossing stable source context; G6 fails on surface differences. G1, G3, G4, G7 pass.

Actual largest source-surface departure: greet .57s, left mantle inner cell986 (longitudinal28/across6), 12.337077mm distance between the matching parameter-square center realized on original and alternate triangles, despite same four 3D corners and exact native P. Actual hinge there worsens 62.273°→77.661°, min normalized triangle quality .50345→.33128. Actual diagnostic plots the two existing native cell triangles at identical scale/view, red marker = original diagonal center, teal = B center. This is a held geometric witness, not fabricated data, not a whole-shell Hausdorff result. No later fitting.

18 actual stock native ordinary GLTFLoader render frames: all actual native consumer Float32 world digests exact at each same-view state. B minimum whole silhouette IoU .9999729; minimum qualified visible mantle .998154, max foreground union RGB error .03199/255. Visual near identity is insufficient to detect the actual local triangle-surface/contact regression. The six prespecified case observations contain only five distinct actual native full-world geometry poses because the two stride clip times give identical full-world pose digests; cameras differ and both cases remain scored under the frozen roster, not treated as independent motion draws. Real original authored motion, not motion-capture truth. No full-model/art promotion.

The prior paired-sheet static matched-diagonal lesson remains valid for its actual hair geometry case (equal-u default65→matched0 self crossings); it does not justify alternate diagonals for nonplanar posed thick-wall cloth. This distinct experiment tests pose-aware per-cell selection, not whole garment simulation or a new LOD. A later method would need explicit physical wall surface/shape constraints including relevant held motion; do not promote or tune this result.

Private replay: verify exact original source path/hash; canonical dependencies/toolkit and current run hashes from prereg. Run original source-only qualifying script, generate fixed render configuration, bundle viewer.mjs with pinned esbuild/Three, build one A and B, seal candidate-receipt plus two GLBs, execute geometry and ordinary capture, then evaluate once; render existing post-score boards and departure witness. Original raw GLBs and private contact face arrays remain local authorized evidence. Only source-safe scripts, receipts, actual diagnostic boards and notebook shared.
