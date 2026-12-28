# GNM bound and convergence sensitivity

The first bounded identity fit hit several limits. This controlled follow-up asks whether further iterations, or a broader head-identity range, can turn that result into a feasible first mesh. B12 reproduces the exact original ±3, twelve-iteration control; C96 extends the cap to 96 with the same ±3 prior; D96 uses the same 96 cap and ±6. The source points, camera procedure, shared sparse basis, ridge and neutral pose/expression remain the same. The historically evaluated held images are reused, so these are sensitivity observations rather than new blind confirmation.

The original protocol and candidate freeze are retained. Use a copy of this source in a fresh external folder, with the exact original Q2/e8 replay (including its output candidate files) available. The historical strict predicate is available from the repository's [exact source revision](https://github.com/realTaki/animake/blob/8fd4d3e2be1bab48ae82166d083803287e909177/base/qa/strict_crossing_gate.py) (SHA-256 4204fede715e5206901397319e660751fbf72c2168a40cf807ad2c4418ff2a9c).

```sh
# With the original replay's external source / model environment and gate:
python run_sensitivity.py fit --original /path/to/original-replay --strict-gate /path/to/strict_crossing_gate.py
python run_sensitivity.py evaluate --original /path/to/original-replay --strict-gate /path/to/strict_crossing_gate.py
python classify_geometry.py --original /path/to/original-replay --strict-gate /path/to/strict_crossing_gate.py
```

Use two CPU numerical threads as in the original protocol. The frozen fit and evaluation receipts, later official skin-exterior component classification and [independent owner audit](owner-audit.json) contain aggregate evidence; model arrays are regenerated from the external official model and actual reference observations. The intersection predicate counts actual strict triangle pairs and separates anatomical groups. It is not a universal standard of skin validity: the unmodified mean already contains internal and exterior pair intersections, and the new pair counts and actual visual folds are the informative comparison.
