# Q9/e1 — Practical geometry operators on actual Willow hair

**Result: both alternative substitutions fail the frozen recommendation gate.** This is a local, real character intervention, not a comparison of autonomous agent models. Prefer the current custom sweep for these locks, and evaluate NURBS or lofts for separately controlled surface and assembly tasks.

## Evidence

[Current executed notebook](experiment.ipynb) embeds the actual four-view source strip, candidate clay renderings, fixed held contour diagnostics and revision geometry. [Frozen protocol](protocol.md), [result](out/result.json), [receipt](out/receipt.json), [raw paired CPU timings](out/timing-samples.json), and [original replay](replay.sh) retain the complete experiment. [Tool source audit](tool-provenance.md) pins actual released code and licenses; [additional tools](follow-on-tools.md) distinguishes optional real methods from untested development APIs.

The three actual source locks use 7, 7 and 10 authored guide pairs (one existing deterministic cheek-row insertion). All arms use the same controls, source camera approximation, clearance, station-frame generation and 57x22 longitudinal/circumferential samples. Each arm evaluates rest and the same local revision: the last two original rail pairs narrow by 20%, with tip X translation +3/-4/-12 mm. Existing canonical A regeneration is byte-equivalent in positions and exact indices, not an approximation of the baseline. Every one of six ordinary exported GLBs reloaded through actual Three.GLTFLoader with exact position/index arrays in all 21 meshes; independent direct GLB decode also verified selected UVs. The 96 actual geometric CPU renders completed without fabricated missing views.

| Actual metric | A: incumbent sweep | B: official NURBS | C: official Loft |
|---|---:|---:|---:|
| Rest whole observed contour, 113 pts | 7.462 px | 7.444 px | 7.462 px |
| Rest held oblique/back, 59 pts | 6.348 px | 6.388 px | 6.348 px |
| Rest selected visible ROI, 10 pts | 2.896 px | 2.843 px | 2.896 px |
| Mean longitudinal tangent-angle P95, six mesh states | 25.458° | 11.628° | 25.458° |
| Directed outside-root strict pairs, rest+edit | 2,248 | 1,829 | 2,268 |
| Strict self pairs, rest+edit | 0 | 80 | 0 |
| Mean proximal revision RMS | 0.432 mm | 0.647 mm | 0.432 mm |
| Median across six per-case CPU medians | 88.24 ms | 90.32 ms | 90.01 ms |
| Median paired rebuild ratio vs A | 1.000x | 1.0155x | 1.0159x |
| Raw vertices / triangles per selected lock | 1,256 / 2,508 | 1,256 / 2,508 | 1,355 / 2,504 |
| Frozen gates passed | incumbent | 8 / 9 | 7 / 9 |

**B:** tangent-angle P95 improves 54.3%, and total counted strict pairs including self decrease 15.1%, but a real long rest strand introduces 80 strict self intersections and the edit affects proximal geometry more. The long lock's previously existing ink points move farther from the replacement surface (RMS 1.52 mm -> 12.35 mm). Visual inspection shows smoothing also flattens the authored hook/volume. B preserves the old station/map and fixed endpoints but cannot replace this actual task's incumbent under the frozen rule.

**C:** every ordered side-ring position matches A; source silhouette results are exact. Native cap/side triangulations change the piecewise linear surface: cheek outside-root head/hair pairs 56/492 -> 58/506 on rest, and hair 492 -> 502 on edit. Deliberately duplicated seam/cap vertices leave 200 raw boundary edges per lock, but position-welded topology is closed with no nonmanifold or degenerate triangles. Native longitudinal U is not the old V station contract (maximum V error 1.0). The observed deployment cost includes the glue and common existing clearance/section frame builder; standalone library tessellation is not a measured human or agent productivity gain.

Both regress strict geometry constraints, not just render aesthetics. Absolute incumbent error of 7.46 px and the visible non-accepted character mean that preserving A's quality is not an artistic pass. The 10 selected visible ROI points are a weak partial observation of the actual strand geometry. Camera yaw/crown registration is nominal from an AI-generated reference; the held directions are held for this operator intervention only, not previously unseen character geometry or true camera calibration. Directed selected-vs-context pair sums may count a selected-selected intersection twice and do not imply intersection-volume measurements. Pair identities are comparable for shared-index A/B: independent review observes new outside-root identities even when aggregate counts fall. C has different triangulation, so triangle-ID equality is meaningless. The strict gate excludes tangent/coplanar contact and adjacency; it is not a universal collision-free certificate.

## Tool decisions for future practical work

- **NURBS:** useful when a coherent curve/surface representation needs controlled fairing and smooth derivatives. Fit the semantic sections, preserve concrete end/root anchors and validate the changed surface for intersections, authored volume, local edit influence and attachment maps. Judge sampled curvature together with authored volume, physical contact and ordinary visual appearance.
- **LoftGeometry:** useful for assembling already-correct section rings into a mesh. Verify side diagonals/caps, welded topology versus UV seams, and station/UV/skin/pigment transfer, especially where thin pieces nearly touch. The current pinned Three.js remains suitable for this representation.
- **Incumbent:** wins this exact matched replacement task because it retains actual current geometry and station contracts; Continue the overall Willow art iteration under the existing editable contract.
- **Optional richer backend:** a separate controlled actual repair via local Blender bpy can compare editable region/face flow, UV and physical export with minimal Three.js while controlling reference, feedback, geometry and acceptance. An MCP bridge gives access to that DCC, not an intrinsic modeling capability. Agent-level visual judgment, semantics, camera handling, use of tools and iterative correction remain distinct factors.

Independent reviewer confirmed all eleven frozen input hashes, historical Git blobs, exact released source, all six GLBs, all 24 camera/arm/state silhouette masks (independent vectorized raster), all 18 selected mesh intersection/root/outside counts (independent plane/barycentric test), actual edit/UV/geometric counts and all nine gates. No retuning. Original result SHA-256 bb022a6924ba50ab9e4e5707c03abc2955d43d7247f99ae21916e2dad7112bc5. The pre-outcome source lock correction only replaced a Python exception class name with RuntimeError; earliest and final manifests retained. The original result and preregistration bytes remain exact. The small [portable source lineage](portable-source-lineage.json) records three reversible source-root-only substitutions; the scientific computations and frozen protocol are unchanged. The current notebook executes real cells against the frozen aggregate and actual rendered board; full replay regenerates the six ordinary GLBs in external scratch.

## Replay

Use the exact original commit f3241a64be7dca9bb7a55d24f552c78a1258247c in a separate checkout, rather than trying to modify current main. Current organization is tasks/willow/; the historic snapshot intentionally retains scratch/willow/ and exact paths/hashes. Node v22.22.1, exact original Three.js 0.179.1, isolated 0.185.0 package lock. Python 3.14 with NumPy 2.3.5, SciPy 1.17.0, Pillow 13 was used. To run, copy the original scripts and lock files to a fresh replay directory without archived out/ results, provide original checkout npm dependencies, and install the isolated version via npm ci --prefix loft185 --ignore-scripts --no-audit --no-fund. Set ANIMAKER_REPO_ROOT to that historical checkout, PYTHON to an environment with these packages, run bash replay.sh. CPU evaluation took 425.2 s on the actual machine; no new model, raw external mesh, remote renderer, paid API or runtime deployment. Machine timings and full timing-containing joint manifest are not expected to be byte-identical on replay. Current archived source and exact result remain unchanged.
