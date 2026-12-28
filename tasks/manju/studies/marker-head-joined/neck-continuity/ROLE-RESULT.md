# Manju: fixed-interface collar-aware neck correction

**Role-local candidate rejected (5/7 preregistered technical gates), not a new research ID or an accepted head.** Baseline is the archived actual joined marker head; the face-only repair being investigated separately is a different physical candidate and is not combined with this one.

The input is the actual Manju generated turntable under its previous fixed-marker registrations, with uncertain pose/collar/rear observations. The same earlier 21 training / 13 historical held frames are used (not a newly blinded clip). The old native neck widens substantially below the chin. This test applies the reviewed collar-aware section estimator only on training observations, then transports eleven existing neck rings into the fitted section coordinates with one fixed transition. Head positions through ring 60, all vertical positions, normals through ring 59, raw index order, UVs, JSON/materials/primitive layout and welded identity are retained. The exported candidate is an ordinary untextured one-primitive GLB, no rig.

| Evidence | Archived A | Candidate B |
|---|---:|---:|
| Actual closed welded mesh | 5,114 V / 10,224 T | identical |
| Strict noncoplanar crossings; open / over-shared / wrong-turn edges; degenerate / fold | all zero | all zero |
| Width at y=1.075H (source metric pixels; lower cut under collar uncertain) | 182.02 | 132.65 |
| Mechanical flare ratio width(1.075H)/width(1.02H) | 1.48394 | 1.08017 |
| 13 held / 219 qualified neck edges, absolute projected error (source metric px) | 6.37540 | 6.82648 |
| Whole ear-excluded held silhouette error (310×400 comparison px) | 1.333978 | 1.337248 |
| Native neck geometric adjacent-face dihedral p95 | 8.306° | 14.640° |
| Native neck geometric adjacent-face max | 50.841° | 50.841° |
| New physical neck edge identities above 40° | — | 0 |

The actual mechanical extent of the lateral bowtie is reduced 83.4%, with a 27.1% lower-width reduction. Held projected visible neck error gets **7.08% worse**; the frozen curvature cap also fails. The lower collar and rear are explicitly unobserved, not truth. Post-hoc description of the same frozen rows: 183/219 held slots change (>1e-6px), and these alone worsen from 2.572 to 3.112px. A further 36 slots are unchanged. No second fit or variant.

Actual matched neutral-clay, depth-tested lattice and source overlays are in `actual-neck-comparison.jpg`; `actual-neck-detail.jpg` shows the identical cropped source neck and orthogonal model diagnostics (detail/ortho display tiles are rescaled, use exact numerical projection, not these display tile dimensions, for measurements). The rear source at frame138 is a historical unqualified prior. **Visual verdict:** A's severe lower spread is removed, especially from front and rear, but B's fixed upper pinch and short transition generate a new ring-like crease/shoulder in the clay profile, e.g. frame86. The source is a continuous jaw/nape-to-neck transition. This is evidence for fitting the transition and tube jointly with a continuity/fairness objective, rather than simply preserving a flawed attachment and shrinking the lower tube. There is not yet evidence for any proposed new repair. Brow/eye/muzzle/ear shortcomings remain unchanged. Keep A as the archived role checkpoint and retain B for diagnostic reproducibility; no homepage update.

## Exact replay

The source/renderer parents are existing role evidence. Provide their original retained directories as arguments, rather than copying the videos or intermediate prepared input arrays. The locked original drivers resolve all current-stage files relative to their own location. Replay in a **fresh isolated directory** containing only source files/locks, no `candidate.glb` or `train-only.npz`; existing fit output is intentionally protected from overwrite. `prereg-source.sha256` and `evaluation-source.sha256` verify the original exact preregistered files independently.

```sh
sha256sum -c prereg-source.sha256
sha256sum -c evaluation-source.sha256
python prepare.py --source "$MARKER_HEAD_STUDY"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -W error::RuntimeWarning fit_candidate.py --source "$MARKER_HEAD_STUDY"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -W error::RuntimeWarning evaluate.py --source "$MARKER_HEAD_STUDY" --renderer "$PRIOR_BROAD_CARRIER_STUDY"
```

Exact marker-head input SHA, acquisition, controls, camera split, source renderer hash and e17 pinned source hashes are in `config.json`; evaluator transitive source hashes are recorded in `external-eval-source.sha256`. The old renderer requires the prior broad carrier assets and cameras and is imported read-only (its main is never called). Actual fit output receipt and same-camera evaluation are `candidate-freeze.json`, `result.json`. The original fit receipt includes historical elapsed time; scientific metrics and exact GLB/board hashes are the reproducibility target, not elapsed times. Actual source scope: fixed camera registrations of generated reference, not truth 3D; local CPU triangle clay/wire, not browser-native color or rig qualification.

Runtime: Python 3.14.4, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0; fit ran 0.327s and actual evaluation 49.207s on PHX.
