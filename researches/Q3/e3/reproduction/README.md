# Research Q3 / e3 — continuous coupled clearance (mechanism experiment)

**Initial predeclared controlled experiment passed. Independent verification is a separate milestone. No production hair shape has passed or changed.** This record has no role geometry, videos, images, or private game mesh data. The diagnostic chart is separate.

## Why this experiment

A real earlier role-specific diagnosis linked wrinkles to pointwise posterior clearance clamps, not only the original swept curve. On the frozen R85 ordinary asset (SHA256 2121a8fd1813666699f9509f17d73209c525271c51ff18cab6d98ec6bb475742), exact instrumentation replay matched all 73 physical mesh P/I arrays. The selected rear outer strand body peak turn increased 3.65° raw →38.76° posterior-clamped →36.17° final; neighboring rear strand 3.77°→27.68°; lining strand 1.04°→31.31°→29.90°. An isolated local smoothing candidate was rejected because real new crossings included 158 garment contacts and no meaningful held-source gain. This is diagnosis/context only; no source-role data is used below.

The protocol then specified a controlled role-independent hypothesis: can a fixed coupled continuous curvature-regularized solve avoid those abrupt station kinks without sacrificing actual cross-layer clearance at matched sample/section/mesh budgets? PROTOCOL.md records the frozen decision and criteria. File hashes were recorded locally at 2026-12-27T21:07:59Z, before optimization; not a claim of public preregistration timestamp. No post-holdout tuning.

## Reproduce

Dependencies measured: Python, NumPy 2.3.5, SciPy 1.17.0; matplotlib only for plot. The original exact role-free strict-crossing predicate was SHA256 4204fede715e5206901397319e660751fbf72c2168a40cf807ad2c4418ff2a9c, available in this repo history at main commit 28f6cb1b6a18aa7329cfc2ae7552f022eeab1929, path base/qa/strict_crossing_gate.py. Pin it for exact original protocol; newer main gate may be independently replayed on frozen output but do not silently substitute it for original.

From unified repo root, in a fresh temporary directory (do not overwrite archived evidence):

    src="$PWD/researches/Q3/e3"
    tmp=$(mktemp -d)
    mkdir -p "$tmp/run"
    git show 28f6cb1b6a18aa7329cfc2ae7552f022eeab1929:base/qa/strict_crossing_gate.py > "$tmp/strict_crossing_gate.py"
    sha256sum "$tmp/strict_crossing_gate.py"
    cp "$src/PROTOCOL.md" "$src/experiment.py" "$src/plot-measured.py" "$tmp/run/"
    PYTHONPATH="$tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$tmp/run/experiment.py"
    PYTHONPATH="$tmp" OPENBLAS_NUM_THREADS=1 python "$tmp/run/plot-measured.py"

If the integration owner uses an e3 subdirectory for this source package, set src to that directory. The original experiment's historical workspace-relative optional gate path falls through to PYTHONPATH inside this replay directory. Keep original source bytes. The result includes CPU times, so a replay need not hash byte-identically; compare actual station/mesh/collision evidence and deterministic numeric tolerances, not timer bytes. frozen-manifest.sha256 uses original workspace-relative paths; check source/protocol separately after relocating.

Original protocol SHA256 12251975746fe7e4cb91ed10329f8186390a49c61c6ef4645de976eaaae1ab41
Original experiment SHA256 518348f919766d09256f8295bf3fe19db4b87c61a6aaadd42e7818b93082ca8c
Original full result SHA256 0fdf8be81eb80923466829032ccde3a6b523c3265d8197699f1a275340a6e526
Original run log SHA256 a55ff63339c89d1a61cd546428b35226b8e25facac70ea79f46d4e7049c8f348

This package contains exact original code/protocol/log and compact validated metrics, no center arrays or mesh dumps. Full result is retained privately; rerun writes its own full result.json with actual deterministic solved samples and exact synthetic pair IDs.

## Results

Method A hard-local station projection / B coupled constraints, λ=0 / C same feasible set with λ=.0015 physical second-difference penalty. Three methods use the same authored 49×12 section topology and same widths/thickness/caps within each layout.

- Two-short FIT: max body turn A60.95° / B36.87° / C2.42°. Strict non-root 0/0/0; A fails normal-direction geometry gate even though strict is zero. B and C physically pass. Root 44 exact.
- Three-high FIT: max A80.72° / B36.87° / C8.31°. Strict non-root 204/0/0, including actual A crossing between strands and within individual solids. Root 68 exact.
- Three-shifted HOLDOUT: max A79.19° / B36.87° / C8.56°. Strict non-root 146/0/0. Root 68 exact.
- Negative impossible layout: predeclared station corridor has .176 lateral clearance deficiency; all arms return explicitly infeasible, no pseudo-mesh passes.
- C all three actual normal-direction/area/winding/closure, fixed physical first7/last5 rings and caps, sampled real wall clearance and exact root pair IDs pass. RMS displacement relative A ratios 1.567/1.364/1.354 (predeclared limit 2). p95 turns C1.89°/5.68°/6.22° vs B33.05°/36.59°/33.04°. Same total physical triangles within each layout: 2420/3596/3604 (includes closed independent obstacles and root block).
- Measured solve time C .200/1.195/.986s, B .011/.024/.059s, A ~0.00007–0.00010s. Exact gate ~.8–1.96s; single CPU timing, no claim of speedup. C uses more compute and more displacement for smoothness. B valid and less smooth; not a false failure.

All preregistered C criteria pass with this fixed parameter on the two fit layouts and one independent shifted-obstacle layout. The plain station projection is not an equally physically valid baseline; B is the valid same-feasible mechanistic control. Hard-local negative face-normal dots are a conservative directional-normal comparison to authored geometry, NOT proof that actual winding reversed; actual winding is independently audited. The strict predicate excludes coplanarity/tangency, and sampled obstacle clearance is not a continuous collision certificate. This test controls planar centerline curves and role-free static obstacles only, not arbitrary moving strands, character hair, animation, or artistic acceptance.

## Next decision

Preserve this controlled positive result and independently verify the exact geometry. Production adoption remains unproven: actual role needs jointly constrained overlapping locks, root domains, realistic varying cross sections and poses, and registered actual source/held visual acceptance. No new production refit from this record alone.
