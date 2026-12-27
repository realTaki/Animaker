# Actual triangle crossing gate

Use after the ordinary index/edge-incidence check: a closed, consistently wound mesh can still fold through itself. Run this on a **shipping GLB**, not a generated topology illustration.

```sh
# Requires Python 3, NumPy and SciPy. These are QA dependencies, not runtime dependencies.
python -B -m unittest discover -s base/qa -p 'test_strict_crossing_gate.py'
python -B base/qa/strict_crossing_gate.py model.glb --node "mesh name" --check
# A neutral mesh can pass while its extreme expression self-intersects.
python -B base/qa/strict_crossing_gate.py model.glb --node "mesh name" --morph 'Open=1' --check
# Optional: only pairs with at least one triangle touching a listed *real* loop.
# The other triangle can be outside the selected region.
python -B base/qa/strict_crossing_gate.py model.glb --node "mesh name" --primitive 0 --loop 'Socket.*' --check
```

The report names the SHA-256, node, primitive, tested domain, raw strict crossing count and first unresolved zero-based triangle IDs. Look up problem pairs in a solid/wire cross-section before editing. A crossing means that a nonadjacent triangle edge passes through another triangle's interior. A bounding-box overlap is insufficient. Mesh-local glTF coordinates are in metres by convention; the interior tolerance is dimensionless. Shared-index neighbours and exact coplanar/edge/vertex contacts are not failures here. Separation by a tiny positive gap is **not** proof of adequate clearance, and exact or degenerate configurations can be missed.

If intersecting surfaces are **intentional**, prefer declaring separate components and testing their required clearance/contact contract. For an in-primitive intentional crossing only: supply a human-reviewed `--allowlist file.json` with `assetSha256`, `node`, `primitive`, exact `morphWeights` for a non-neutral test, and `pairs:[{"triangles":[i,j],"reason":"specific design intent"}]`. Exceptions must match the exact bytes, node and primitive; stale entries are rejected, and raw totals and reasons remain in the report. Do not blanket-exempt a region.

This scans one primitive in its mesh-local coordinate layout. Unless supplied by `--morph NAME=WEIGHT`, **all POSITION morph weights are zero**. The command intentionally does not evaluate a scene’s default weights, rig or animation curves. Use more than one `--morph` for a documented combination. Sample halfway, extrema and asymmetric combinations; zero at a finite set of poses is no proof between them. Repeat per primitive; inspect component-to-component contact and actual posed/animated meshes separately, including blink, bends and a return. It does not cover shader displacement, coplanar overlaps, clearances, or every degenerate case. Dense, overlapping sheets can require substantial time and memory: start with a relevant semantic region when available.

