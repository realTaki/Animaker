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


## Cross-primitive posed contacts (Python API)

A clean primitive can intersect a **different** primitive only while blinking/bending. The same gate exposes `cross_exact(Pa, Fa, Pb, Fb, selected_a=mask_a, selected_b=mask_b)`. Pass actual posed POSITION arrays and integer triangle indices in a **single common coordinate frame and unit**. Each optional boolean mask selects triangles of its corresponding primitive; if a mask is empty, the function raises rather than reporting an untested domain as zero. Results retain original `[face_a, face_b]` zero-based IDs in caller order, exclude A/A and B/B, and can be compared across fixed-topology revisions after checking identities. Report the complete raw set; existing intentional embedded roots are not automatically exemptions.

For ordinary fixed meshes in a verified common chart, the existing `mesh(glb, node, primitive, morphs={"Expression": 0.5})` gives actual additive POSITION morphs and source triangle indices. It returns **mesh-local** positions: apply actual full node hierarchy transforms to a common frame before crossing, and use a stock loader or baked evaluator for skin/animation/shader-deformed positions. Do not guess at a bind transform. For example (already calibrated, unskinned geometry only):

```python
_, A, Fa, _ = mesh(asset, "Fixed hair", 0)
_, B, Fb, _ = mesh(asset, "Head", 0, {"Blink": 0.5})
# A = A @ La.T + ta; B = B @ Lb.T + tb  # verified world transforms, if needed
pairs = cross_exact(A, Fa, B, Fb)
```

Record asset SHA(s), both node/primitive names, exact weights or sampled animation times, the common transforms, masks/regions and pair IDs. Use rest, each end state, mixed/intermediate/asymmetric weights and observed actual playback as appropriate. In independent real asset checks, neutral can give zero while a static fringe crosses moving eyelids; intermediate ink can likewise enter a skin surface even if its endpoints are clean. A finite set of zero results cannot establish continuous no-collision. This API uses the existing strict noncoplanar intersection predicate, not a swept-volume, near-clearance or coplanar-overlap test. It does not infer intended contact or simulate skinning/physics. The existing command line and single-primitive allowlist remain unchanged.
