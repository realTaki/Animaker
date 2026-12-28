# Q2/e15 — Joint lower-face and neck transition on actual Manju

**Strict 6/9 numeric rejection, visual rejection.** One actual role-local extension of the joined-head study. Compare unchanged archived Manju marker carrier A, the previous lower-tube-only B (5/7 negative), and one new joint multi-ring C. All three retain 5,114 welded vertices /10,224 triangles, actual raw vertex correspondence, original y, directed topology and UV. B's six fitted tube parameters and C's six independently active scalar offsets have equal control dimension, not identical semantics or authoring runtime.

C uses two fixed broad C2 displacement profiles per lateral radius, AP radius and AP center, protected frontal/upper support, actual source-visible jaw/neck edges, actual adjacent physical facet fairness and a conservative lower-width prior. The new native lattice moves 1,436 of 5,329 raw position vertices; exact 3,891 protected P plus coincident unchanged points, exact all y and 3,797 protected normals. The fit reads only the 21 frozen training masks and corresponding estimated camera origins, with 1,322 admissible jaw and 318 neck slots. One solve, 24 function evaluations, 0.944 s on PHX. No second C or held refit.

| Actual result | A archived | B lower-only | C joint |
|---|---:|---:|---:|
| Width ratio (y1.075H / y1.02H) | 1.484 | 1.080 | 1.070 |
| Width at 1.075H, source metric px | 182.02 | 132.65 | 123.48 |
| Held 13 views / 219 visible neck edges MAE (px at H=520) | 6.3754 | 6.8265 | 7.2627 |
| Held 810 visible jaw/nape edges MAE (px at H=520) | 4.6268 | 4.7831 | 4.8672 |
| Held head contour, ear-omitted (310×400 px) | 1.3340 | 1.3372 | 1.3476 |
| Actual neck adjacency dihedral p95 | 8.306° | 14.640° | 14.414° |
| Actual broader transition adjacency p95 | 10.356° | 12.864° | 15.796° |
| Actual neck max dihedral | 50.841° | 50.841° | 61.889° |
| Actual broader transition edges >40° | 6 | 6 | 31 |
| Raw physical strict intersection / bad topology / zero area | zero | zero | zero |

C removes 85.5% of the baseline lateral flare excess and reduces the lower cut width 32.2%. But the observed neck MAE worsens 13.9%, p95 and max physical curvature gates fail, and 25 new >40° edge identities appear in the broader joint (17 in the old neck band). Six of nine gates pass; no automatic promotion. A/B common historical metrics and per-row supports replay exactly within 1e-9; the independent actual board directly displays the changed native shape. The source is the same previously viewed user role AI-generated bald turntable, with estimated marker cameras and historical train/held shape-only split; no actual hidden 3D collar/rear truth.

Actual visual review: C removes much of the lateral bowtie, yet produces more wrinkled, discontinuous-looking neck folds in profile, notably f086. B also has a visible circumferential crease. The reference instead has a continuous smooth jaw/nape-to-neck shape. C does not fix the foundational face, nose/muzzle/eye form, ears or whole art; the model is a static unrigged carrier. The stored normals are updated only on adjacent changed physical vertices; geometric dihedral measures use actual triangle normals independently of shade appearance.

A useful negative lesson is that C2 regularity of a displacement profile does not guarantee smoothness of an inherited parameterized surface. In this trial, the normalized mechanical prior residual norm fell 6781.3→0.876 while actual fairness residual norm increased 67.23→101.45 and training neck MAE increased 8.216→8.869. This is an observed tradeoff of one prelocked objective/control basis, not an impossibility result for all joint fitting. Favor a genuinely coherent lower-head/neck construction with physical tangent/section and observed feature constraints before considering another aggressive under-collar correction. No further candidate here.

[Actual matched comparison](actual-joint-comparison.jpg) • [Actual transition detail and five orthos](actual-joint-detail.jpg) • [Frozen protocol](protocol.md) • [Numeric result](result.json) • [Candidate freeze](candidate-freeze.json).

## Replay

The archived reader uses actual stored results and original analysis images and can be opened without external role geometry. Regenerate C only in a fresh external directory with these exact source files and pinned manifests, using the previously archived source/renderer evidence. Frozen source/normal/GLB inputs and source/camera/ROI identities are in config.json and the two prior role readers; renderer transitive source identities are in external-eval-lineage.json. No raw GLB, train-mask arrays or duplicated source video in this study package. Original A/B role GLBs and acquisition are exact external inputs; the source role checkpoint remains unchanged.

```sh
sha256sum -c prereg-source.sha256
python prepare.py --source "$MARKER_HEAD_STUDY"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -W error::RuntimeWarning fit_joint.py --source "$MARKER_HEAD_STUDY" --baseline-b "$NECK_CONTINUITY_STUDY"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -W error::RuntimeWarning evaluate_joint.py --source "$MARKER_HEAD_STUDY" --baseline-b "$NECK_CONTINUITY_STUDY" --renderer "$PRIOR_BROAD_CARRIER_STUDY"
```

The evaluator uses the original pinned physical mesh predicate and previous actual triangle raster with identical fixed source-registration cameras. It checks all common A/B prior metric values and edge rows before accepting any new measurement record. Native static 3D clay and wire, not full browser PBR color or animation; unknown collar and unqualified f138 rear excluded from primary fit and held. Original elapsed 73.672 s evaluation and 0.944 s fitting. Reproducibility target is exact candidate and numerical data, not timing.

### Canonical single-reader archive

The [canonical Q2/e15 notebook](../experiment.ipynb) retains the original experiment and this actual follow-up. The author's [handoff lock](original-handoff.sha256) and [archive lineage](archive-lineage.json) preserve the staging reader identity and two exact historical helper Git blobs; the reader-only cells are appended rather than maintaining a second notebook. To reproduce the original fitter's `pinned-fit/` layout without duplicating shared helper sources in Git, qualify the exact external inputs and stage only the locked source into a new external directory:

```sh
python replay.py --repo "$ANIMAKE_REPO" --source "$MARKER_HEAD_STUDY" --baseline-b "$NECK_CONTINUITY_STUDY" --renderer "$PRIOR_BROAD_CARRIER_STUDY" --source-video "$MANJU_BARE_HEAD_VIDEO" --out "$NEW_REPLAY_DIRECTORY"
cd "$NEW_REPLAY_DIRECTORY"
```

Then use the original three commands above. Omit `--out` for a read-only qualification. The historic candidate and measurement are not replaced by this staging action. The original study tree, actual boards and frozen result remain byte-exact.
