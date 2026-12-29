# Q3/e35 — Narrow actual owner2 pigment direction assay

**Held qualification 5/5; primary 2/5 reject.** Separate single-owner scope after e34 three-owner STOP. Selected only by measured input signal, not held UV direction. Actual CC0 native Akane (minto_akayama / 山野重工赤山派閥独立支部, [creator’s actual release](https://booth.pm/ja/items/8861598)), one physical owner2 1,330T in original complete 48,135T context. All five opaque native unlit original baseColor textures, controlled level-zero RGB capture; actual native visibility/owner mask oracle, not automatic identification. Native projected UV V signless tangent is a local longitudinal proxy, not semantic hair flow or recovered 3D. No altered source geometry, no external model, no reconstruction.

Five new development views supply 16,724 shared eligible pixels, no prediction angle/UV truth. Eight fresh held views only after release. Frozen A: mask iso-distance tangent; B: original pigment structure-tensor isophote tangent. Predictions only see same RGB and source visible owner mask; independent native source re-render exact RGB/mask PNG byte-for-byte after prediction freeze and only then evaluate actual visible native UV V projected angular truth.

| Actual held common support (15,028 pixels) | A mask tangent | B pigment tangent |
|---|---:|---:|
| Mean absolute unoriented error | 6.381° | 9.808° |
| Median | 2.831° | 3.689° |
| P90 | 12.901° | 24.714° |
| Within15° | 91.32% | 85.83% |
| Valid coverage of native-truth safe domain | 99.676% | 14.009% |
| Equal-view macro mean (7 views with ≥20 matched) | 10.455° | 8.407° |

B improves the strongly oblique 297.5° view (2,434 matched, A14.136→B4.755° mean), and 107.5° view (41 matched, A38.101→B7.800°), but regresses in the large other views; one 192.5° view target entirely hidden. The equal-view mean improves because of the unweighted view distribution including the tiny 41px view, while paired micro mean and P90 degrade. Fixed 4px lattice sensitivity confirms micro 6.454→9.825°. B on the bright observed highest intensity quartile matched pixels has mean11.755° vs A6.629°; other intensity B7.431° vs A6.077°. This is an *observed luminance stratum*, not proof of highlight identity/cause; no lighting perturbation. Distinct safe-distance strata likewise show B higher mean. True UV V geometry proxy and source paint may differ, and dense adjacent pixels are not independent samples. One actual source owner, no art or population claim.

**Practical scope:** a visible pigment flow cue may supplement a mask on specific views, but this fixed local image method neither reliably replaces the mask tangent nor supplies dense valid direction everywhere. Do not use it generally, and test a separately registered confidence/fusion method before adopting. Existing strict thresholds kept, no retuning and no best-view selection.

Public archive only code, aggregate results, source/candidate per-observation receipts and scalar charts; native original/derived imagery, projected native vectors and actual per-pixel error arrays stay private. [Protocol](protocol.md) · [Actual aggregate notebook](experiment.ipynb) · [Result](result.json)
