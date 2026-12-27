# Q1/e2 — Prospective sector-sensitive abstention replication

**Status:** completed, independently verified controlled result; limited new original fixture pass with measured risk/coverage trade-off, not a universal calibration method.

**Design.** Four predeclared fresh original random geometry/camera/noise seeds (104729, 130363, 170141, 196613), each rigid/one-sector/three-sector marker drift; matched true masks and true camera. Use 32 training, 12 validation, 12 logically held and 16 guard views; camera-marker and independent marker tracks separated. The earlier feature/silhouette veto remains unchanged. New experimental abstention if leave-one-whole-sector training-only refit changes recovered yaw >4° or ≥2 knots reach the stated ±8° bounds (absolute knot ≥7.99°). This is an e1-derived hypothesis, not a universal confidence interval. Choose both decisions before held truth is opened.

**Metrics.** True known-camera angular MAE, false accepts (including harmful corrections), false rejects, coverage and accepted-case conditional MAE, and independent held region support. Beneficial true improvement >0.05° in the locked protocol. Retain failures without retuning.

**Evidence lock.** Original preregistration SHA256 ff2db69464241e5073502aa4c2d568f7203f0f4b73c67b398b65be44fb3e3ea, before generation; [e1 counterexample](../e1/README.md). Measured result: 3 harmful false acceptances → 0; two beneficial false rejections and 7/12 accepted under the new rule. Actual chosen angular MAE over all cases 1.515263° → 0.951606°; selected seven calibrated cases 0.474406° versus their nominal 1.698346°. Conditional result is not all-case error. This independently checked result is a coverage/accuracy trade-off on the four original shape families, not a generalization claim. Initial frozen selection SHA256 db46c67f39ad08a33f8cc13d8abc717f189740b80400be36f984ca64e724891c and final result lock SHA256 4c16f3716ed74beecbdc3dba248a49cf1a9b236b3a25112a680446611342ea79 verified by independent QA via exact source/prereg/solver/candidate lock and re-evaluation of all twelve truth/selection values. [Actual source-free result note](result.md) SHA256 78e0acb2e430dcea86c5d896dbc65137727e539dd2fc3fe60ab07107e24ec498. No raw fixture data or role coefficients.


## Reproduce the four-shape original replication

[Verbatim source instructions](REPRODUCTION.md) · [frozen protocol](preregister.json) · [compact original summary](actual-summary.json) · [source freeze](source-freeze.json) · [frozen original artifact hashes](frozen-replication-receipt.json). Use Python 3.12.16 for the original exact environment, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0. No OpenCV/VTK needed for e2. From repo root make a fresh writable external Q1 copy, preserving shared solver:

    WORK=$(mktemp -d)
    cp -a researches/Q1 "$WORK/Q1"
    cd "$WORK/Q1/e2"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B generate_new.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B fit_select_new.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate_new.py

The independent PHX ARM64 replay on Python 3.14.4 with the same numerical libraries produced the original four-source freeze byte-for-byte, identical geometry proof and all twelve case categories/decisions, with small optimization last-bit variation in the held receipts (not a byte-exact full replay). [Aggregate independent replay receipt](reproduction-phx.json). No thresholds changed, no source/role data or generated artifacts included. Use the actual compact truth and risk/coverage metrics, not selected-subset error as all-case mean.
