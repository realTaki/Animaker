# Q4/e10 — Native animal-ear articulation: can two genuine swivel functions replace six free root angles?

**Negative beyond a restricted axis family.** On one real source's six genuine unseen authored ear-only static gestures, both methods pass only 2/6 under the strict physical + shape + held-raster gate; the 2D compact model fails prelocked noninferiority. A development-only one-axis prior captures three near-Y gestures to <.023mm with fewer unique checks, but markedly misses three actual out-of-family gestures. The less constrained A6 is materially better on the latter, though its bounded optimizer also fails. Do not interpret this as impossibility for all native ear rigs or as an optimum established by the limited search.

## Actual source and qualification
[Akane original v1.0 PC / creator 山野重工赤山派閥独立支部](https://booth.pm/ja/items/8861598), source CC0 1.0. Original FBX SHA664dddfd… exactly identical to embedded Unity package. Native dog ears532V/1056T, native rig107 bones/5 weight-active bones, original hair/head context13531T and original texture RGB. Actual original raw FBX weights positive but sum residual up to .149690 (488/532 >.001), so **both source reference and candidates** use normalized original positive proportions, same original bind/rest translation and hierarchy. Native rest readback <5e−13mm; actual author neutral reflected extrinsic ZXY angular residual .03066° against actual FBX local bind. Source original CE03_wink development only: author near-pure Y rotation offsets, actual native motion RMS26.697mm, real train ordinary RGB change5659/5550px. Fixed host cached renderer vs full source scene exact4/4 at train0/+90. Source author's other gestures with translation curves excluded, no Unity runtime/PhysBone or capture parity claim.

Prospective original six rotation-only clips CE01_jito, CE02_smile, CE05_pien, CE06_sick, CE07_ikisugi, CE14_melt. All6 qualify (source observed ordinary training RGB changed3230–7710px, true motion/domain and source visibility gates). Exact opaque source train lock db85b92e… and candidate freeze865be372…; labels/actual author target P/angles kept source-private until frozen, solver reads neutral rig cache plus ordinary opaque RGB only. Original source P/I/UV/J/normalized W, other bones and actual host fixed; candidate output is native root rotation offsets, no geometry editing.

## Controlled comparison
A: free native-relative X/Y/Z for each ear root, 6 coefficients. B: same source-compatible direct LBS with neutral X/Z, independent Y for each root, 2 coefficients. Both receive same ordinary calibrated orthographic front/profile yaw0/+90 at224px, same actual source texture/occlusion/RGB+foregound loss, same 273 requested proposals per case including identical 105 shared Y-subspace seeds/refinements. Then matched 168 requests A14×12 and B42×4, no retune after held. Original bbox space, calibrated span .36m fixed. Five actual new held yaws −65,−35,+35,+65,+135 at384px, each source 5/5 eligible.

| Genuine author gesture | Source strict host pairs (not zero) | A/B native RMS mm | A/B max-ear rotation error deg | A/B held loss | A/B novel host pairs | True-Y B diagnostic RMS mm | A/B absolute |
|---|---:|---:|---:|---:|---:|---:|---|
| CE05_pien |1543|13.452 / 26.812|25.08 / 27.19|.05143 / .19011|665 / 860|23.698|fail/fail|
| CE01_jito |1508|.01571 / .01571|.0153 / .0153|.000226 / .000226|0 / 0|.01016|pass/pass|
| CE02_smile |1309|.01145 / .01145|.0088 / .0088|.000090 / .000090|2 / 2|.00961|fail/fail physical|
| CE06_sick |1347|.01252 / .02260|.0150 / .0246|.000189 / .000257|0 / 0|.01016|pass/pass|
| CE07_ikisugi |1396|8.598 / 25.772|17.86 / 38.31|.09377 / .26148|588 / 941|33.657|fail/fail|
| CE14_melt |1348|21.615 / 24.320|38.39 / 47.16|.17206 / .31661|632 / 935|34.492|fail/fail|

Actual source-known true-Y diagnostics simply hold x/z at neutral and set y to actual author Y *after freeze*. This diagnoses representation effects, **not the best possible 2D projection** and never an estimator input. Mean15.313mm, three out-of-family cases vs small near-Y cases clearly differ. The A6 residual is a bounded observation/optimization failure, not proof of fundamental nonidentifiability. Actual held images are native render diagnostics, not human camera capture.

## Locked metrics and result
Per-case: RMS≤2mm, each ear rotation≤2.5°, held mean RGB loss≤.035 and foreground IoU≥.99, at least three eligible actual held views, zero *new source-relative* strict ear-self/ear-host or degenerate triangle IDs. Source native self counts 0–17, host1309–1543, degenerate0; same strict original source vs predicted actual posed geometry contacts, no claim source absolute collision-free or runtime dynamics. All6/6 both held support, A/B 2/6 full gate. Near-exact smile has two new host IDs, fails honestly even though image and geometry look virtually exact.

| aggregate | A6 | B2 |
|---|---:|---:|
| Native RMS (mean per-case mm) |7.284|12.826|
| Mean max rotation error (deg) |13.561|18.783|
| Held mean loss |.052961|.128129|
| Held foreground IoU |.991037|.974646|
| Held changed RGB cue IoU |.893211|.766198|
| Novel host pair occurrences |1887|2738|
| Novel self/degenerate occurrences |0/0|0/0|
| Requested/unique objective calls |1638/1469|1638/833|
| CPU fit s (sum actual case timers) |53.90|30.33|

B noninferiority1/4 only (pass-count equal; absolute mean RMS, rotation, held loss margins fail). The computational saving is real on this bounded implementation, but the compact family does not safely generalize to these six source gestures. Visual boards personally read: jito/smile/sick nearly identical across renders; strong source CE05/07/14 visibly differ with wrong ear tilt/roll, especially B. In practice use compact swivel only where actual rig and observations qualify that motion family, otherwise retain multi-axis controls and validate physical contact. Additional author gestures with position curves need separate model, not guessing translation.

## Immutable recording and replay
Original prospectively sealed protocol b7aac884…/source code lock22559867…; source acquisition wrote all14 existing RGB PNG and all six actual source P, then JSON serialization failed on NumPy boolean. Separate lock-only source qualification recovery built Python booleans and verified identical source data/whole pixels; no change to thresholds, inputs or fitter. Candidate freeze865be372… original, same matched single fit. Original final evaluator emitted all90 held PNG and both actual complete boards, plus all six precise stdout results; final JSON likewise failed on NumPy bool. Recovery only reconstructs final receipt from exact existing held PNG and frozen arrays, rechecks actual source visibility/neutral raster using exact original renderer and source-only pixel parity, recomputes original physical arithmetic, no candidate rerender/fit/camera/measurement change, preserves original emitted boards and all90 PNG SHA. Final actual original evaluation b2e2adef…. Both original failure logs and code, recovery code and separate receipts retained. Archive public scalar summaries preserve all case/held/physical/source identity data without source true angle, fit coefficient or raw native position/topology/texture arrays. Actual CC0 native source board safe. Optional private replay `python replay.py ORIGINAL_SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT`; no network, exact original archive and native QA methods. Original qualification path-only adaptation documented. Single current executed reader notebook; no model/fit in reader.
