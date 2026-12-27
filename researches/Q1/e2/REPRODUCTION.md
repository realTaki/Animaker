# Q1/e2 — independent randomized abstention replication

See preregister.json, camera-abstention-replication.md and actual-summary.json. Source and result hashes from the actual run are in source-freeze.json and frozen-replication-receipt.json. The common solver is byte-identical to e1; the full exact fixture generator is new. No raw generated arrays/GLBs or private source data are committed here.

In a **fresh writable copy** of Q1 (preserve relative common/solver.py symlink), from e2 run:

    python generate_new.py
    python fit_select_new.py
    python evaluate_new.py

This creates four fresh seed directories; the generator refuses to overwrite an existing seed directory. The selector explicitly masks TRAIN/VALIDATION and does not read truth; preserve its generated freeze file before evaluating test truth. All actual source geometry/masks/marker visibility are independently generated from explicit indexed vertices and pure NumPy; no prior role or fixture source data are accessed. Dependencies: Python 3.12.16, numpy 2.3.5, scipy 1.17.0, Pillow 13.0.0. No VTK/OpenCV dependency for e2. Regenerated hashes/numerical results should be verified on differing versions. The reported 4-degree criterion is a finite exploratory risk/coverage tradeoff, not a universal threshold. No refit after test.
