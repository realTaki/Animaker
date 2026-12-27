# Q1/e1 — source-camera counterexample

See known-camera-veto-counterexample.md and actual-summary.json. This is the independent original known-geometry experiment; prior real-source camera calibration is retained as private evidence and explained in the canonical source-calibration method document, not included as source data here. Actual numeric artifact hashes are preserved in frozen-benchmark-receipt.json.

In a **fresh writable copy** of Q1 (preserve relative common/solver.py symlink), from e1 run:

    python generate.py
    python fit_select.py
    python evaluate_test.py

This regenerates original indexed geometry, exact observation/mask data, validation-only frozen decisions and logically held test metrics. The source is procedurally authored from scratch. Do not tune decisions after the test. No externally acquired mesh/images are used. Dependencies from the original run: Python 3.12.16, numpy 2.3.5, scipy 1.17.0, Pillow 13.0.0, opencv-python-headless 4.11.0.86, vtk 9.3.1. If the controlled versions differ, verify results and regenerated hashes rather than claiming exact replay. The source/solver are original neutral source; frozen summary contains measured evidence, not role data.
