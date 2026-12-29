# Q9/e36 — Native hair owner-conditioned skin weight interpolation

**Result:** scoped pass (all 9 geometry/binding qualification gates, 5 primary weight checks and 3 secondary diagnostic-pose checks). On one native real reference hair model, exact physical owner-aware KNN4 substantially improves interpolation of missing skin weights, particularly when neighbouring independently bound pieces are geometrically close. Ground-truth owner and original bind are supplied in B, not automatically inferred.

| Actual held result | Shared-space KNN4 A | Same-owner KNN4 B |
|---|---:|---:|
| All 4,775 query vertices, mean W L1 | 0.12336 | 0.03666 |
| Geometry-risk 1,323, mean W L1 | 0.10382 | 0.02169 |
| Risk owner macro mean W L1 | 0.09237 | 0.02349 |
| All queries, four non-rest pose RMS (mm) | 3.3751 | 0.7527 |
| Risk queries, four non-rest pose RMS (mm) | 3.0188 | 0.3832 |
| Risk queries, four non-rest pose p95 (mm) | 2.8269 | 0.2412 |
| Worst individual full pose error (mm) | 47.2617 | 29.1607 |

Source: Bunny-Motherpecker by **motherpecker**, [actual VRoid Hub reference](https://hub.vroid.com/en/characters/7357700832670675910/models/5013753885218344539). Actual native selected HairBack and Hair, 28,216T, 22,170 used indexed vertices, 14,438 exact physical positions, 107 position-connected owners. Mesh, coordinates, weight tables, source/derived imagery and per-vertex errors remain private. This reader contains only original scripts, protocol and aggregate evidence with generated owner ordinal statistics.

The source has **no authored animation clips**. Non-rest poses are four deterministic local perturbations of the 12 original native Hair root joints; actual source hierarchical bind and original W supply posed target positions. This is not measured/captured motion, VRM spring simulation, a transfer to a different topology, a contact result, or whole-rig approval. Original native W and posed readback exact to numerical precision; exact-position duplicates never leak across train/query. Both methods same donor observations, k=4, inverse Euclidean distance, four joint pruning. B has known physical owner per query (the true position-connected component, not necessarily a semantic authored lock). Source selected as a deliberate stress-case inventory before method fitting; subgroup selection inside experiment uses donor/query geometry alone. A aggregate neighbour interpolation mass across owners 0.6703 (risk 0.9130); B zero by construction.

The improvement is not universal: 1,407 full-query weights have lower L1, 1,207 worsen, 2,161 tie; only 77/107 owner full means decrease. Some source physical owners may still have steep or changing native weight gradients; B worst held posed error 29.16 mm. Preserve source actual vertices/skin owners if known, do not automatically accept all predicted values, and separately verify deformation/contact on a genuinely remeshed working model. The correct engineering lesson is not to pool close independent moving locks when a valid true owner is available.

Read the exact prospective [protocol](protocol.md), [executed reader](experiment.ipynb) and [aggregate result](result.json). Scientific result is weight-estimation proxy and diagnostic posed-position comparison, not a render or visual art test. The plot shows actual measurements, not illustration/synthetic source.
