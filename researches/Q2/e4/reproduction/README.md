# Q2/e4 — reproducible original synthetic counterexample
This **small source-only package** reproduces the already completed fixed-camera silhouette-identifiability experiment. Original source SHA and final receipts are recorded in Q2-e4-result.md and expected-receipt.json. Three predetermined coefficient cases include two deliberately opposite witnesses; these are not independent population samples. No proprietary, HJT, CC0, exam-role, or character assets are involved.

- preregister.json: exact immutable pre-data protocol.
- experiment.py: portability-only variant of original frozen experiment; the single absolute QA import is replaced with ANIMAKER_QA_DIR and an exact SHA check of the same canonical strict intersection source. All mathematical geometry, rendering, candidate generation, holdout, metrics and gates remain unchanged. Record original and portable source digests separately.
- expected-receipt.json: compact original numerical evidence, all 13 actual synthetic GLB hashes, and canonical digests of both full original numeric receipts. Normalization removes only source-relocation provenance, its induced freeze hash, and wall-clock durations. Every other result field is covered.
- verify-replay.py: exact replay check, deliberately fail-closed on any silent numerical/geometry drift.
- board.py: optional figure regeneration from actual rerun synthetic GLBs; original visualization code with its recorded original freeze hash replaced by the fresh freeze/readback consistency check. No geometry changes.
- Q2-e4-result.md: mathematical derivation, results and limitations from the original run.

## Run
Use Python 3 with the pinned numerical dependencies, and the existing repository's canonical strict crossing module. The precise frozen strict gate digest is recorded and validated at runtime. Install requirements only in an isolated env when needed. From the repository root, set SOURCE to this package's actual directory; use a **new empty external work directory**, not the tracked source tree:
    
    python3 -m venv /tmp/q2-e4-env
    /tmp/q2-e4-env/bin/python -m pip install -r "$SOURCE/requirements.txt"
    WORK=$(mktemp -d)
    cp "$SOURCE/experiment.py" "$SOURCE/preregister.json" "$WORK/"
    ANIMAKER_QA_DIR="$PWD/base/qa" /tmp/q2-e4-env/bin/python -B "$WORK/experiment.py"
    /tmp/q2-e4-env/bin/python -B "$SOURCE/verify-replay.py" "$WORK"

A successful exact verified run checks all 13 GLB bytes and normalized full frozen/held result receipts. Runtime and source-location-only digests differ by design, not fit or geometry. The comparison requires the same actual strict-gate code and numerical behavior. A different CPU/BLAS/library may yield differing last bits; such a run is not an exact replay unless the verifier passes. Preserve that mismatch rather than changing the protocol or masking numerical drift.

For the optional Chinese-caption figure, install Noto Sans CJK Regular and Bold in the system font locations used by board.py, copy the board source into WORK then run it with that same Python. It is explanatory visualization, not part of fit or gates:
    
    cp "$SOURCE/board.py" "$WORK/"
    (cd "$WORK" && /tmp/q2-e4-env/bin/python -B board.py)

All created GLBs, raw generated receipts and image stay in WORK; none are included in this source-only package. Exact fixed cameras are known and internal 2D marker correspondence is an oracle, not a detector for real RGB. No held retuning or art/model promotion.
