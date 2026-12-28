# Q2/e10 — Contour-controlled editable shell and local normal relief

Open [the experiment notebook](experiment.ipynb) for the current actual evidence, source, and clay comparison. The first real controlled experiment uses the extant exact Q2/e9 HJT Lumine source and its actual three independently generated AI normal maps. This follows the reported Live2D workflow principle of [base shape from contours, then attenuated local Poisson relief](https://x.com/yskim_3271/status/2136643059677106556), [skull silhouette rebuilding when normal-derived seams are rough](https://x.com/yskim_3271/status/2135950691164409934) and [separate facial parts](https://x.com/yskim_3271/status/2135921328087793844). The experiment is not a recreation of the creator's teeth or full skull algorithm.

## Actual result: primary local-relief criterion rejected (4/5)

Same actual 3 observed masks, camera calibration, prior generated normal estimates; source truth depth/geometry evaluator only. Source masks and semantic labels are oracle. All six arms share the frontal sample lattice and the same actual open editable 1,923V / 3,648T coarse mesh. This is a front single-valued shell, not a reconstructed rear skull or anatomical edge-flow rig.

| Arm | Direct observed MAE (mm) | Local high-frequency MAE (mm) | Near/mixed held mesh MAE (mm) |
|---|---:|---:|---:|
| A silhouette hull front | 16.631 | 2.133 | 15.171 |
| E absolute AI normal | 12.337 | 0.810 | 10.402 |
| B contour ellipse base | 7.910 | 1.518 | 5.761 |
| C front-only high | 7.915 | 1.408 | 5.784 |
| **D multi-view high** | **7.932** | **1.431** | **5.790** |
| H multi-view bounded low+high, diagnostic | 7.723 | 1.354 | 5.543 |

D vs B improves local high frequency 5.73%, below the frozen required improvement 10%; other four noninferiority/coverage/boundary gates pass. No default promotion. C front-only shows slightly better local relief than D's approximate three-view projection, consistent with uncertain layer registration. Prespecified H diagnostic gains 10.82% local, 2.36% observed and 3.78% held vs B; this is a useful next direction, not a rescue of the primary gate.

Contour B itself provides a useful macro control signal against E: depth errors drop, forehead second-difference roughness 4.048→0.202 mm; adjacent geometric dihedral >30° edges 649→26. All arms share their actual grid P/I topology and boundary196, nonmanifold0, degenerate0. D maximum actual relief 1.95mm, preserves the upper skull band. Scope: one real subject and already observed pose holdouts, not a new subject or pristine held set.

The **actual images reject an artistic claim**: B/C/D/H lack recognizable orbital/lip/nasal geometry, the global row ellipse mixes ear and face widths causing an eye-height stripe, while E retains more recognizable (but malformed) facial detail. From the fit-only row geometry, at y132→148 near the ear row the frontal radius increases 65.4→73.4 px and inferred depth center decreases 24.1→12.3px. This highlights why numeric macro improvement alone is not adequate. B neck absolute error ≈24.1mm; profile true coverage only 41–43%; rear actual mesh coverage 0 (correct abstention with open front surface). Geometric source and clay board confirm the silhouette shape is not a semantic face. Use a genuine existing authored semantic base, separate facial layers and controlled medium-scale relief in the next bounded repair rather than smoothing the entire front into an ellipse.

## Data / exact replay

[Q2/e9](../e9/) holds original three AI-generated input bytes, full source acquisition and truth/fit procedures. This study does not duplicate images. It requires those exact earlier private observation arrays and frozen AI-normal candidate arrays outside the repo. Earlier e9 public metadata includes original exact candidate array and observation hashes. The prepare_e9_replay.py adapter creates a fresh external input tree from actual privately replayed e9 arrays only after checking each byte hash against the original archived receipts; it retains the original receipt bytes as metadata and symlinks to the verified arrays. This handles timing-dependent whole-run JSON without silently substituting a different numerical candidate. The author tested all 10 needed array digests and all four archived receipt bytes using actual retained e9 data. This adapter is post-score packaging; preregistered scientific source files remain exact.

    # Reproduce e9 privately using its original three generated normal-map files.
    python prepare_e9_replay.py --replay-e9 "$E9_PRIVATE_RUN" --archived-e9 ../e9 --output "$E10_PRIVATE_INPUT"
    python fit.py --e9 "$E10_PRIVATE_INPUT" --output "$RUN/private-frozen"
    python evaluate.py --e9 "$E9_PRIVATE_RUN" --frozen "$RUN/private-frozen" --output "$RUN/results"

The evaluator reads the actual e9 private known-source truth receipt/depth/semantic/normal files only after the e10 fit has frozen. No raw HJT assets, original textures, per-vertex coordinates, private controls, masks, normal/depth arrays or candidate meshes are included here. Source original scope/HJT license caveats remain in Q2/e9. Actual aggregate/figure and original protocols unchanged, CPU fit 0.58s, evaluator 16.95s, exact observed result and freeze retained. A full replay can have different runtime fields while numerical arrays should reproduce. Original source normals not accessed by fitter (only mask/labels of the previous observation files), AI relief from actual e9 fitted fields, no new generation or direct source coordinates.

Review scope: parent independently viewed actual clay board and rejected aesthetic result. The owner independently audited all six exact frozen candidate meshes with an alternative indexed z-max determinant raster: all 54 held arm/view rows, six observed depth/local-high residual values and the primary gates reproduced (max scalar difference 0); see [owner audit](receipts/owner-independent-audit.json). The actual result is a geometric-method rejection, not a finished model. The local-relief negative is retained.

## Actual native Manju extension

[Controlled follow-up on the independently authored Manju semantic anterior cage](manju-extension/README.md): all actual native geometry/UV and protected source channels verified, but the primary two-view bounded normal residual failed 3/5 fixed gates. Actual held profile error worsened 34.1%, three new >10° physical edge turns, no strict crossings, no artistic promotion. The role-provided actual normal maps f000/f040 remain one canonical copy in [Manju inputs](../../../tasks/manju/inputs/README.md). Independent actual QA confirmed four native meshes/readback and held source comparisons. Inspect both stages in one maintained notebook.
