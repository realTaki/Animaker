# Q3/e3 — Continuous coupled layered clearance

**Status:** completed scoped synthetic experiment, independently verified. Actual role diagnostic and controlled original synthetic result exist; no general solver, production role geometry update or artistic approval.

**Design.** A smooth centerline/RMF sweep may develop sharp kinks at discrete postprocess clearance caps. Identify causal operation by reproducing geometry and comparing raw/postprocess stations. Original synthetic control compares equal-topology closed strips plus obstacle: pointwise clamp A, smoothness-off constrained B, jointly constrained continuous regularization C; preserve fixed roots/rings/caps/layer order. Test held obstacle and deliberately infeasible fixed-neighbor corridor. Physical direction/normal, topology and strict contacts are separate actual gates.

**Evidence to date.** Historical role R85 exact source-stage replay matches all 73 physical hair meshes P/I (60,544 triangles); one rear outer lock turn 3.65° raw→38.76° at hard cap→36.17° final. A local smoothing experiment adds genuine layer/cloth contacts and is rejected. Original independent synthetic pre-run protocol, same 49×12 closed-section budget: three fit/held scenario maximum turn A 60.95/80.72/79.19°, B 36.87° each (strict0), C 2.42/8.31/8.56° (strict0; A 0/204/146 crossings). Fixed root/rings, body max/p95 improvement, RMS and impossible-corridor rejection recorded initial pass; C slower than B, no speed claim. Independent review reconstructed the actual indexed geometry from frozen controls without a new solve. The current canonical strict gate SHA256 21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8 independently gives exactly the same crossing pair IDs as the historical test; root contact IDs/counts (44/68/68) and fixed rings/caps unchanged, nonroot A 0/204/146 versus all-zero B/C, with identical curvature/p95/RMS. This is a scoped discrete physical gate, not continuous clearance. Not a demonstrated general solver or finished hair.

**Sources and locks.** [Role-free proposed authoring/diagnostic contract](../../../base/neutral-study/continuous-cross-layer-clearance.md), exact source-note SHA256 8f6277c592564e5e963ba5cd543b1b0d91a353ba7482986302f71fd663deaacf in 0582710f49f565eac96815df53f25a4d641b6de2. Original synthetic prereg SHA256 12251975746fe7e4cb91ed10329f8186390a49c61c6ef4645de976eaaae1ab41, source fingerprint 518348f919766d09256f8295bf3fe19db4b87c61a6aaadd42e7818b93082ca8c, initial aggregate result 0fdf8be81eb80923466829032ccde3a6b523c3265d8197699f1a275340a6e526. Historical role source [Manju migration receipt](../../../scratch/manju/migration-receipt.json). No role/output mesh or source image included.


## Reproduction (original role-free source)

The [source package](reproduction/README.md), [locked protocol](reproduction/PROTOCOL.md), [original implementation](reproduction/experiment.py), [compact original metrics](reproduction/metrics.csv), [decision](reproduction/decision.json) and file manifest are preserved verbatim as the historical run record. The older package README describes verification pending at the moment of its creation; the current independent outcome is recorded above. All code and fixture geometry here are newly authored for Animaker's original synthetic experiment (repository license MIT); no reference meshes, copied source-asset data or third-party implementation are included. The original source intentionally uses the exact historical crossing predicate, not a renamed approximation.

Run from repository root in a fresh external temporary directory. Install the existing pinned base QA requirements (NumPy 2.3.5 and SciPy 1.17.0 suffice for the experiment); use the project's normal Python. A separate optional plot script requires matplotlib; it is not needed for measurements or validation and is not added to the project dependencies.

    src="$PWD/researches/Q3/e3/reproduction"
    tmp=$(mktemp -d)
    mkdir -p "$tmp/run"
    (cd "$src" && sha256sum -c file-manifest.sha256)
    git show 28f6cb1b6a18aa7329cfc2ae7552f022eeab1929:base/qa/strict_crossing_gate.py > "$tmp/strict_crossing_gate.py"
    test "$(sha256sum "$tmp/strict_crossing_gate.py" | cut -d' ' -f1)" = 4204fede715e5206901397319e660751fbf72c2168a40cf807ad2c4418ff2a9c
    cp "$src/PROTOCOL.md" "$src/experiment.py" "$tmp/run/"
    PYTHONPATH="$tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B "$tmp/run/experiment.py"

The output is written only to the temporary run directory. Do not regenerate or overwrite frozen repository receipts. Compare actual physical gates and deterministic metrics, not the full result digest across architectures or CPU timer fields. The [PHX replay receipt](reproduction-phx.json) records independently reproduced gates and measured cross-host numerical differences; it is not a replacement for the frozen original source/result fingerprints.
