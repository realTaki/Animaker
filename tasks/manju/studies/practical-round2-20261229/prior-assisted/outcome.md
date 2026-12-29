# Manju round-2 V5: one prior-assisted anatomical placement correction (reject)

## What this actual trial asked
Can the existing native V5 editable head be adjusted from actual measured role observations and a weak same-character geometric prior, without modeling the head anew? We target the two clearly identifiable anatomical regions (ear placement/size and physical eye aperture), not whole-face squeeze/flatten or new pigments. Exact original V5 and previous native same-body head remain untouched. Source is AI-generated film, calibrated only approximately; the historical shape-only frames were seen in earlier development, not blind. No true held source 3D. Original source raw crop has visible asymmetry/roll. `observations.json` manually reads actual native source pixels before viewing candidate projections; uncertain grazing/hidden anatomy unlabelled. `protocol.md` and file lock predate fit. Seven alternate frames for fit, six for historical comparison, exact fixed source camera and crop axis. No source geometry hidden in fitting; the old same-role model is an explicit weak geometric prior only.

## Actual method and results
Use the existing `calibrated_measurements.projection_jacobian` on the same historical `Camera`. Actual V5 native visible owner raster yields 16 qualified source-region train supports (7 near ear,5 near eye,2 far eye,2 far ear). Visible extrema are per-camera bbox support, not stable named point triangulation. A smooth window field jointly transforms actual native P and N/morph targets, both sides with shared scales (side-specific vertical translation), weak prior from old native optical shape and cranial side envelope. Ear and optical exact local geometry are coupled to surrounding skin; original physical neck/oral and hair/body P/I/UV/material/skin/rig retained. One fit, ten true bounded least-squares evaluations; predicted support mean 20.98→6.61 raw px. Eye width +9.62%, height +8.06%, raise 8.07/10.04mm; ears width scale .726, inwards 22.16mm and lower 13.71/6.69mm, depth reaches -15mm bound (uncertainty). 436 skin rows changed; min local sampled Jacobian .342 (not a global injectivity or fairness proof). Same actual 34,824T/83 parts. F(P+d)-F(P) transport and inverse-transpose normals. Candidate froze before true held scoring.

Actual held **native visible owner** support: eye bbox MAE 11.50→3.65 raw px (68.3% relative), ear 27.93→9.14 (67.3%). All four source gates pass, but global head silhouette still far behind prior and slightly regresses from V5: prior .97832, V5 .94268, candidate .94197; held mean raw source contour 2.413/6.301/6.501px. No invisible/occluded observations silently omitted at eval; 5 eye and 7 ear support comparisons. All source errors are design image diagnostics, not native truth. `source-evaluation.json` preserves every actual observation and raw metric row.

**Reject the candidate** despite useful measurement-led parameter control. Personally viewed true stock held, full bust and face-animation outputs. Eyes raised/widened and ear placement/size improves relative to V5, but the physical clay has conspicuous new grooves along the temples and orbit/nose transition, pinched side silhouette, and the source whole head is still unlike the model. Native closed anatomy/eye boundary preserves manifold/winding/zero degenerate and actual mouth. Actual strict head×hair support crossings increase 30→49 and EyeSmile physical union9→11; no promotion. Actual native original clips/body/hair resources remain unchanged. No geometry fit or retry after evaluation. Physical/metric details in final summary and QA receipts. 

## Replay (exact private source inputs)
Existing PHX toolkit exact 09860945... and original sealed practical round2 V5 in parent folder. Source prior and source acquisition stay private and immutable. Run with prior verified role/camera/source files present:

```
PY=${ANIMAKE_REPO}/.venv/bin/python
cd ${ANIMAKE_MANJU_PRIOR_ASSISTED_WORK}
sha256sum -c prereg-inputs.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY anatomical_fit.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY evaluate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY verify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $PY ../qa.py candidate-prior-assisted.glb candidate-qa.json
for k in held-bare body-bust expressions; do $PY ../capture.py "$k-config.json" "$k.png"; done
$PY reader_boards.py
```

Frozen candidate exact raw source has independent native GLB direct readback and actual stock GLTFLoader. `prereg-inputs.sha256` includes private external locators; original raw assets not copied to source-only handoff. Handoff reader is an actual executed Python notebook with exact inline actual source/old/V5/candidate/real clay/wire and animation figures. Current V5 is still a provisional prior not an accepted model. No canonical or role default changes, no network/model API calls. No extra fit following this negative.
