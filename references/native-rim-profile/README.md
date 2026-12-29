# Native-rim Hermite profile — source-backed verification

Optional functions in [base/fit/native_rim_profile.py](../../base/fit/native_rim_profile.py); [usage](../../base/fit/native-rim-profile.md). Original source role bridge and independent earlier native leg shape, no new model generated, no source asset bundled.

![Actual source native shapes and unfitted section comparison](actual-native-rim-geometry.png)

![Measured profile widths and native section diagnostic](actual-native-profile-diagnostic.png)

[Actual aggregate receipt](native-replay-receipt.json), [native verification adapter](../../tools/qa/check-native-rim-profile.py).

**Actual Manju source-role replay:** original old native shape 5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476; earlier locally validated native bridge ccf4768156cd8c3e2554d6150ecd6fa3098d216a245e97c28e307505c806a1d3. Actual native lower16/upper72, 17 adaptive ring rosters exact, native 765V/1442T POSITION, indices, JOINTS_0 and WEIGHTS_0 exact. Original continuous profile and derivative 321×176 values max difference0. Arc/chord/turn sample and section metrics delta0, analytic meridian curvature summary within 1.5e−14/m. Existing independent physical seam audit re-used: exact actual end P, opposite physical halfedges, lower/upper p95 9.839°/3.583°; adjacent bands included in receipt. Actual exported native bridge radial rays all13,904 single hit, no misses/multiple, p95 .0766317mm error vs *intended* continuous radial profile, max .1660mm. These reproduce original author receipts; earlier physical pose/role art verdict is not rerun.

**Separate real native sample:** earlier Willow B native 1b041f29e07912f61dbb8c2a8337e2854e0eedecf2f4a58c9b70f9d9e56a4fbf, actual Bare leg l/0 851V/1584T (23 native rows, 36 stations plus UV closing duplicate). Actual original rows4 and6 are known endpoints, with outward geometric normals from native retained rows 3–4/6–7. Compare to existing original middle row5; no fit or new mesh candidate. Native middle width/depth 82.233/86.489mm, profile 82.118/85.880mm; native bbox center XZ73.379/4.745mm, profile73.089/4.962mm. Actual middle per-phase radial mean/p95 .239/.435mm, max .531mm. This is an independent geometric observation on known native shape, not source-image reconstruction, hidden anatomy accuracy or whole role acceptance.

### Reproduction

Run unit tests from the optional files with existing Python/NumPy (11 analytic API checks only):

    python -m unittest discover -s base/qa -p test_native_rim_profile.py

Actual role replay requires existing external original role fixtures and source code. Adapter arguments: repository root (module), actual current base/qa path (PosedGLB and patch_seam_audit), sealed historical Manju role study folder with original profile_base.py and native/private inputs, exact previous Willow B GLB, output folder. Use the original source dependencies in the historical work area, with PYTHONDONTWRITEBYTECODE=1. If another machine stores paths differently, adapt the external fixture path adapter, not the measured geometry or formulas.

    python tools/qa/check-native-rim-profile.py --repo . --qa-source base/qa \
      --manju /path/to/verified-Manju-role-study \
      --willow /path/to/verified-Willow-B.glb --out ${ANIMAKE_NATIVE_RIM_PROFILE_REPLAY_WORK}

Optional --no-plot makes numerical replay independent of Matplotlib. Original numeric runtime on PHX roughly four seconds, images extra. No source model copies or private point arrays are in this optional package. The prototype's earlier plot-only variable name collision was corrected before final receipt/figures (all numerical checks already passed); source/metric method unchanged.
