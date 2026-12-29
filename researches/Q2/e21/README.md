# Q2/e21 · Recover native anterior identity shape controls from two views

**Positive, scoped known-source inverse identification.** Source silhouette alone cannot observe an interior identity deformation. On four actual artist-authored native Sick CC0 anterior face shape-key endpoints, adding 13 visible semantic dimensions to the same 23 sparse contour dimensions recovers five signed control families much more reliably. This tests reusing a good source-native function/parameter dictionary, **not** reconstructing an arbitrary head or a new person.

## Actual source and design

- MITUBASINA, Sick v1.1, [creator's item](https://booth.pm/ja/items/8664885), CC0 description recorded in Q2/e18 source-provenance receipt. Original archive SHA `6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8`; actual FBX `320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074`; original Face_Color atlas `acea5e291caf5875340005f9473770912449bfac8e07d62bad7a23fed59b943d`.
- Real anterior main shell 3,306 triangles/1,695 vertices, native open rear48/neck36 loops; 24 actual original anatomical groups selected (9,854T) including native visible optics/oral components. **No rear skull exists in this source**, no rear-completion result, no new topology/export/rig claim. Original FBX/atlas not redistributed.
- No separate original creator alternate identity prefab proved by the available native curve/name or indexed override scan. Four actual native authored key endpoints (+1 stored key strength, *no made-up blends*) selected from the original 10 shape keys: contour narrow, jaw long, nose up, eye seat down. Source-native neutral and ten true deltas are known dictionary inputs; target endpoint coefficients and target mesh are evaluator-only. Targets are not independent new people; investigator knows which original native endpoints were acquired.
- Fixed actual original native camera/raster gauge 480², 1,806.574 px/m, yaw0/+90 train; -30/+30/-60/+60/-90 actual held generated after candidate freeze. Rendered from actual licensed native geometry with original UV atlas (unlit nearest lookup, not the creator's material shader). Depth-winning source-native component masks are explicitly oracle-quality observations; real external image annotation or CV equivalents not validated. Visible near iris/lid only, not hidden far eye; nasal ink and mouth pigment are 2D markers, not anatomical XYZ landmarks.
- A contour only, B identical contour plus 13 local visible dimensions. Both same five signed families, same positive/negative source delta basis, same neutral prior, same 21 source-probe dictionary, same finite-difference bounded least squares and ≤165 paired forward calls (shared bank physically rendered once). Per-group residual normalized by square root of actual qualified rows. No held fitting. Explicit source/evaluator/ROI locks and original code included below.

## Absolute and comparative criteria (frozen)

Mean across four exact source cases: signed coefficient MAE ≤.10, active key error ≤.15, selected original vertex RMS ≤.75mm, target-moved RMS ≤1mm, visible common anterior held depth MAE ≤.75mm, and **zero novel strict selected/skin triangle-pair IDs** relative to each exact native author state including both inherited blink and jaw-open stress endpoints. B relative gates: ≥20% coefficient/selected/moved error reduction where nonzero, plus coefficient/selected/depth/visible-semantic-IoU noninferiority. See exact `protocol.md` rather than interpreting every diagnostic as a pass threshold.

| Mean actual metric | A contour only | B contour + semantics |
|---|---:|---:|
| Signed coefficient MAE | .05009195 | .00007786 |
| True active signed error | .25045977 | .00038929 |
| Selected native RMS (mm) | .820490 | .000131666 |
| All original native RMS (mm) | 1.050089 | .000152790 |
| True moved vertex RMS (mm) | 1.486962 | .000582334 |
| Held common visible anterior depth MAE (mm) | .189702 | .000033633 |
| Held visible semantic IoU | .864573 | 1.000000 |
| Held visible semantic center error (px) | 1.975004 | 0 |
| Novel selected strict pair occurrences (12 states) | 90 | 0 |
| Novel skin strict pair occurrences (12 states) | 2 | 0 |
| Absolute gate pass | 2/6 | 6/6 |

B passes all 7 relative gates. Both arms achieve **zero discrete measured final data objective** on every case, despite A's erroneous eye seat. Actual source eye-seat-down changes all 23 contour measurements by exactly 0 px, but front iris center Y by +12.50 px, profile near iris Y by +12.63 px, paired brow Y +11.11 px, near lid Y +12.68 px. A's best dictionary score ties neutral (margin0) and native eye seat stays 0 instead of −1. Its eye-seat case selected geometry RMS3.281mm, true moved vertex RMS5.945mm, held visible semantic IoU.4583; B recovers exact native geometry and IoU1.0. Other endpoint cases both recover their known native family; B does not uniquely win them. Tiny differences in reconstruction for near-exact jaw/nose reflect discrete pixel objective and neutral penalty.

Actual normalized data singular values at neutral A = [4.4005,2.7946,1.6869,.6443,0], B = [6.7584,4.4015,2.8963,2.7923,2.5437], numerical rank4→5. Effective modes for .1px change at .1 coefficient step 3→5, for 1px change at .1 coefficient step **both0**. This is an actual finite-difference sensitivity proxy, not a statistical CI, detector robustness or evidence at realistic 3–5 px AI/hand-label noise. A comparatively insensitive observation map explains why small errors can matter even with known source functions.

## Native stress and remaining restrictions

Apply the unchanged original artist `vrc_blink` and `jawOpen` +1 deltas separately to each actual identity endpoint and each inferred identity. This is actual native stored expression-superposition stress, not an independently authored combination/recording, rig deformation or full animation certificate. The source itself has many actual strict pairs across its native stacked anatomical layers and some same-skin pairs. B introduces no novel IDs relative to these exact source states; **not zero collision overall**. All evaluated selected components retain the original indexing, materials/UV basis and shape family deltas. Source known posterior missing, fixed frontal/profile views only, native layers/pigment perfect oracle labels. No generated-image fit, new identity generalization, arbitrary-head shape or character art pass.

## Read / replay

One executed reader: [experiment.ipynb](experiment.ipynb). All results are actual frozen source data and evaluations; reader re-reads masks/measurements, hashes, scores and selected physical result arithmetic without rerunning optimization. Actual color full-angle, clay/wire, compact eye-seat and native expression boards are kept at full resolution in `results/`. The source observation masks and RGBs actually presented to the fitter are in `observations/`. Full original native source arrays and candidate position files remain private with exact hashes; `author-native-targets-receipt.json` is the evaluator-only small truth receipt revealed after fitting.

Original one-run scripts (`qualify_native.py`, `inspect_author_presets.py`, `identity_model.py`, `measurements.py`, `acquire.py`, `fit.py`, `evaluate.py`) and original dependencies/locks are unchanged. The code uses the original PHX execution layout; original source-lock paths are experiment provenance, not a general installation requirement. To fully replay on another authorized machine obtain exact creator archive locally, map its directory and the exact pinned repository dependencies (source-lock hashes) to the original scripts using an explicit path adapter, work in a fresh artifact directory, run qualify/acquire/fit/evaluate in order; never overwrite frozen original. Held ROI prelocked after fit *before* held evaluation; the evaluator copy-before-wire presentation amendment was before any held source render, no metric, geometry or solver change. Actual rendered source winner alpha anomalies all zero in the tested views.

Post-freeze extraction `signed_family.py` provides pure signed native basis evaluation and grouped fixed-row pixel residual; `measurements.py` fixed real-source roster plus reusable pixel mask statistics; `fit.py` transparent bounded algorithm. The generic helper is **not** itself an automatic landmark detector/whole-head fitter or compatibility guarantee. `check_signed_family.py` checks all eight actual frozen native candidate arrays byte-exact and all 168 prior source probe / eight final observed objective values exactly. Tests include 15 invalid contract guards. No new rendering/fitting for extraction. Reuse with independently validated camera, semantic visibility, actual compatible topology, appropriate operator and held physical gate.

Related: Q2/e4 true patch observation identifiability; Q2/e18 actual head-source/identity sensitivity; Q2/e19 regional actual donor-to-target 9 vs151 controls; Q2/e20 native expression dictionary inverse; Q4/e3 native viseme dictionary inference. No duplicate experiment of those scopes.
