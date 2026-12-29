# Q9/e43 — Native skeletal anchors: Euclidean versus surface-geodesic binding

**Strict reject, both 4/5 absolute and B 2/3 comparative.** A useful limited weight-estimation effect, not a new model, a general automatic skinning result or an incumbent replacement.

Can surface rather than Euclidean distance reduce weight leakage across nearby, separately moving fingers? On one actual native Pilot R212 right glove, use identical known bone segments/fan and geometry-only high-confidence native surface anchors, identical inverse-distance-fourth-power normalized four-slot weighting, exact original cuff and same smooth 12mm graph-distance collar. A uses Euclidean distance from a seed; B uses shortest native mesh edge-path distance, both include the same seed's actual bone-axis distance. This tests a surface-path metric, not a heat-equation solver. No donor interior W or motion-aware optimization; true original skin weights and native posed geometry are evaluator-only. Original raw P/I/N/UV/rig/morphs/animation semantics and full old native BIN prefix exact; only selected glove W/J changed. All unedited 21,931 raw Torso W/J rows and 132 actual cuff rows exact.

**Real input qualification.** Select the original right glove by actual skeletal midpoint proximity, not original skin labels: 4,648 raw / 4,489 position-welded vertices, 8,846 triangles, one open 130-edge physical cuff, Euler1 and all 17 owner groups have 54–709 actually qualified geometry-only seeds. Actual source close but geodesically distant geometry appears in the input: 126 directed distinct-digit seed neighbour queries within 5mm Euclidean, 56 have graph distance ≥2× Euclidean, 10 graph ≥20mm. This is an actual topology risk, not ground-truth improvement. Real original Idle_Glove/Stroll/Run/Jump_Start original animation finger excursions qualify; 12 fixed .17/.46/.79 phases plus default original neutral. Original neutral is already posed (raw bind→world max45.4mm), so compare actual native neutral separately and do not mislabel it exact bind.

| Actual metric | A Euclidean | B graph-geodesic |
|---|---:|---:|
| Author-relative native W L1 mean | .269385 | .226025 |
| Pooled 12-state native source pose RMS | .499669mm | .433458mm |
| All 13-state max posed source delta | 6.95589mm | 6.09816mm |
| Worst state face normal difference p95 | 15.9009° | 11.8520° |
| Worst state edge relative length difference p95 | .1501 | .1226 |
| Novel exact proper hand self-pair occurrences | 1 | 51 |
| Novel hand vs other original Torso | 75 | 66 |
| Novel hand vs original Coat | 38 | 13 |
| Total novel exact proper source pair occurrences | 114 | 130 |
| Native actual sample rows (own CPU comparison) | 62,088 | 62,088 |
| Maximum actual live/native CPU error | .000141mm | .000140mm |
| Absolute prereg | 4/5 | 4/5 |

- Both pass G1 exact input geometry/cuff/rig/unaffected original skin and posed readback, G2 normalized nonnegative max four influences, G3 actual held RMS≤2mm/all-state max≤10mm, and G5 actual ordinary native loaded world P CPU parity ≤.05mm. Each fails strict G4 novel same-source triangle identities. Original source itself has actual inherited contacts: neutral35 self/201 other Torso, motion2 self and201 other Torso per sampled state, one Idle_Glove .17 actual Coat536. Report identities added/removed separately; original intersections are not candidate justification.
- B improves mean W L1 16.10% (C1 pass) and all 12 sampled source motion phases (C3 noninferiority pass). Pooled RMS improves 13.25% but only .066211mm absolute, missing the jointly locked .20mm meaningful-effect gain (C2 fail). Actual source motion near-source error is small and ordinary/clay appearance differences are subtle.
- Most important failure mechanism: B has 49 new proper self-pairs in the actual Idle_Glove .17 phase alone. Native geometry-nearest anatomical face classification is 39 palm/palm and 10 palm/forearm, at the wrist transition; A has one palm/palm. B additionally has two index/middle novel pairs in actual neutral. The reporting-only actual projected face-center witness is not an inferred intersection position or visual depth claim. Source thumb-root W L1 still high (.8668→.8616). A purely surface-path metric helps distal finger support but does not constrain an articulated palm/wrist seam or maintain contact. Further work should explicitly respect native transition support and actual contacts, not tune a numerical weight-error gate. No rerun.

Timing: source baseline36.22s; A/B actual field and native export .300/.244s; independent actual held geometry/strict contact155.42s; stock all three original and candidate renders/pose readbacks completed. Descriptive timing, no speed claim. True stock ordinary native each T/A/B at 13 states 62,088 original selected/exterior control reads; native absolute error under .00015mm. Selected original source actual neutral/Idle_Glove .46/Run .46 in two views and native ordinary/clay colors. The first CDP interpreter was missing websocket; used existing system Python to read the same already-rendered READY page; no reload or rerender. The native original source is retained unchanged and the candidates remain private/not deployed.

Single executed reader, exact protocol, qualification/actual evaluation/ordinary stock receipts, actual source-derived diagnostic board. See archive-scope.md for source-only reproducibility. No claim of full body rig, full-model/swept/near-contact physical qualification or artistic acceptance.
