# Q10/e3 continuation — same-owner one-step depth residual
**Strict result: 6/8 gates, rejected as registered; useful local depth-slope mechanism, no automatic outline default.**

The original Q10/e3 shell experiment and published 19-case selective-outline B technical result remain unchanged. This separate offline continuation reuses their actual 19 frozen Willow/Pilot opaque native G-buffers after publication (not newly collected independent test views), with the same fixed source identity, actual camera, depth/flat geometric N, physical owner IDs and original authors' semantic protected-owner labels. Original B is the exact baseline; C changes only depth branch thresholds through a conservative min of raw jump and valid same-owner one-step left/right slope residual. No renderer, model inference, geometry/rig/material edit, fitting or imported third-party implementation. The conceptual source was Vastxie's slope-prediction discussion as reviewed by the project; the implementation here is independent.

Exact readback: all 21 raw input NPZ identities (two previous rest source-qualification frames and 19 fixed held view/pose/morph records), raw pass byte hashes with the original storage flip restored, and all 19 prior B mask hashes/9 integer score fields plus outside-width arrays replayed; original independent native rest ray qualification remains true. No new score used to change method, thresholds or views; seven small indexing-only unit cases pass. Actual 19 frames from two roles are dependent samples, not 19 independent generalization trials.

| Locked actual comparison | B published raw rule | C slope residual |
|---|---:|---:|
| Same-owner plane-consistent direct depth pairs | 22,806 | 132 (−99.42%) |
| Same-owner plane-inconsistent direct line pairs | 4,540 / 4,552 | 4,406 / 4,552 (97.05% of B) |
| All final ink, fine pixels | 483,230 | 386,264 (−20.07%) |
| Exterior recall, 26,346 true foreground edge pixels | 100% | 100% |
| Direct physical cross-owner line decisions | 62,396 | 62,396 |
| Final actual owner-transition near-line coverage | 66.1693% | 65.0247% |
| Direct original normal augmentation cues | 56,611 | 56,611 |
| **Legacy raw-dz** strong-depth recall (circular proxy) | 100% | 99.9329% |
| **Legacy raw-dz** far-from-permissive false ink | 7,257 | 7,257 |
| **Legacy raw-dz** false near optical/mouth zone | 3 | 3 |
| Added ink on visible optical/mouth owners | 4,276 | 4,258 |
| Median outside line width, output px | 1.0 | 1.0 |
| Unsupported actual Willow blink toggles, 4 pairs | 0 | 0 |
| Median detector time, ms (descriptive) | 40.97 | 69.29 |

Both roles lose substantial plane-consistent depth cues (Willow 12,786→52, Pilot 10,020→80). Yet actual plane-inconsistent possible step-line support falls Willow 206→152, Pilot 4,334→4,254. G5 fails the 98% pooled retention and case noninferiority (Willow static0 62→52, smile 83→56; Pilot static1 640→584, static3 135→125). G2 fails although direct cross-owner pairs are exactly unchanged: removal of nearby same-owner ink changes actual **final** near-line coverage. Five Willow blink cases lose 2.32–2.58 percentage points in that coverage; pooled decline 1.145 points exceeds the 0.5-point gate. Exterior recall is exact, width and actual same-camera blink temporal stability pass. No raw-domain false-ink reduction on the old scoring proxy: intentionally suppressing slopes that exceed its raw threshold necessarily changes a detector judged by that same threshold. Do not interpret old raw-dz masks as independent truth.

The locally planar and plane-inconsistent labels use separately captured actual flat-normal direction and fixed orthographic camera pixel pitch, not the candidate's one-step adjacent-depth predictor. Their strict two-endpoint support is a conservative local consistency/inconsistency proxy, **not** actual same-triangle identities, proven self-occlusion, or artistic crease labels. Physical source-native owner ID also need not mean one connected surface or one stylistic line. Different owner boundaries are actual observed transitions, not all desired ink. About 5.77M of 5.96M examined same-owner pairs pass the non-grazing support predicate; ambiguous, grazing and unsupported cases are not silently assigned geometry truth. This separation makes the measured real tradeoff stronger than merely reporting a circular raw-edge score but does not prove visual correctness.

Actual [fixed comparison board](actual-outline-slope-board.jpg): Willow's profile/rear and closed-eye head show thinner thick rim regions, with much reduced ink close to smooth frontal/neck/hair contours. Pilot changes are subtler in dark hair. The red removed-pixel overlay highlights both useful thinning and potentially important structural tracks. No independent human art preference or full role material/runtime QA was measured. Retain as a diagnostic idea for steep-surface false depth ink and test real owner boundaries / independently supported discontinuities before any future adoption; the frozen C must not become a default. No rerun, tuning, second candidate or threshold adjustment.

Runtime: actual Dot managed CPU, one thread, complete scoring/figure 14.513s, peak RSS 202,536 KiB, source-only qualification .840s /126,620 KiB. Existing NumPy/SciPy/Pillow only; no renderer, installation, paid inference or new source files.

## Replay and custody
[Protocol](protocol.md), [prereg lock](prereg.json), [code](compare_slope.py), [two-source eligibility](source-qualification-slope.json), [actual scalar result](result.json), [actual run receipt](run-receipt.json), [input-manifest](input/TRANSFER-MANIFEST.json). The exact 21 private actual G-buffer NPZs remain in original Q10/e3 author custody; not included here. The input manifest records their original SHA/bytes and exact canonical baseline source/receipt auxiliaries. Restore these authorized bytes from the original private e3 held/qualification capture and canonical selective-outline follow-up source, verifying the manifest in one fresh ignored scoped job copy. No source asset/model GLB or raw G-buffer pixels are published. In the fresh copy, retain the exact input relative paths and run `python3 -B compare_slope.py --phase qualify` then `python3 -B compare_slope.py --phase score`. Use one thread and the recorded caps, and do not overwrite stored evidence. Wall-time values naturally differ; report actual parity rather than silently changing the frozen method. The compact board is existing user-owned role imagery with fixed grid and applied diagnostic masks, not source-model geometry or data reconstruction.
