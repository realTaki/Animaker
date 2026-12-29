# Q9/e48 — Hidden native body parameters from clothed source observations

**Scoped exact point-identification benefit; complete practical-ambiguity claim fails.** B (additional actual fitted-garment contour) recovered all 4 actual original body/garment author endpoints exactly; A (visible skin mask only) 2/4. True mean unobserved native body RMS .42408→0mm, active body .37920→0mm, garment .53094→0mm. B all 4/4 per-case absolute and 5/5 relative exact-point gates, but the distinct prereg ambiguity criterion (≥25% candidate-count reduction in at least half cases) fails: only 1/4. Worst source-truth hidden RMS bound in the broad stated plausible set improves5.868→4.015mm (-31.6%); remains large. Therefore mixed overall robust-identification evidence. No promise of arbitrary clothed-to-body reconstruction, unconstrained continuous optimization, observation noise robustness or art.

## Actual native source and fair inverse
Actual CC0 Akane PC1.1 creator [source](https://booth.pm/ja/items/8861598), original FBX SHA6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926; existing source qualified Q9/e6 actual native Body8435V/16732T and original fitted inner torso component1814V/3506T, same 107 actual native rig joints. Original source texture material bindings directly read: body atlas a2db5b41… and garment C_undertights1f4bfce4… both authentic alpha fully opaque; actual ordinary unlit color renderer. Prior Q9/e6 is forward native garment transfer, Q9/e48 is inverse using known exact original fitted garment/body author dictionaries. No garment shape estimated or transmitted; original gloves excluded per actual Q9/e6 source. Source neutral/actual dev-only Chest_L +1 RGB 0/+45/+90 at 384² confirms skin/garment simple RGB classes precision and recall1 on all six actual source views. Dev skin mask IoU .998324/.997623/.994871 vs garment .981922/.974376/.950953 (actual garment change clearer), prior source receipt248de8bc… and actual qualification board81cae25f….

Prospective protocol087d53af… fixed before targets: new authentic native single-key author endpoints Spine_M, Chest_Slim, Shoulder_Slim, Chest_M; actual source neutral and 7-branch known original native body+matching garment dictionary. A competently renders the **same assembled clothing** and only scores actual visible skin RGB mask; B adds actual visible dark garment mask equally. Same 147 requests/arm/case (7×21 w0…1 step .05), 141 actual distinct source-native candidates (six duplicate neutral requests cached), 282 shared actual render calls, same source ordinary RGB 256² yaw0/+90 actual calibrated .52m torso crop. No target part mask or target truth P/key in solver, no source visibility mask secretly used in objective. Actual target author endpoint lies exactly in known dictionary by design. True shape and known source visibility owner only acquisition qualifier/evaluator. New actual true held geometry plus five actual RGB views (-90,-45,+45,+135,-135) 384² after frozen candidate 005f77bc…. Observation lock c3284f34…, evaluator4176e39c…. Crop intentionally clips neck, thighs, extended arms; all image metrics on fixed 2px inset, not entire body. No postheld tuning.

Actual source qualification 4/4: source RGB mask precision/recall≥.98 and >1000px both classes each view, actual source garment shape change≥20 pixels across train, significant true source body vertices missing from sampled winning body faces≥30 and≥10%. True body active & hidden support defined from original winning body faces in same two clipped assembled views; not guaranteed hidden only by garment or all-view occlusion. Actual source skin/garment change:
| actual source author endpoint | native active / unobserved significant V | skin changes two views (px) | garment changed (combined px) |
|---|---:|---:|---:|
| Spine_M |327/229|2/8|109|
| Chest_Slim |1717/1543|116/206|1570|
| Shoulder_Slim |364/173|174/61|105|
| Chest_M |366/293|0/0|140|

## Actual exact point results
| source target | A selected native key, weight | B selected | A/B true active body RMS mm | A/B true hidden body RMS mm | A/B true garment moved RMS mm |
|---|---|---|---:|---:|---:|
| Spine_M |Spine_M .90|Spine_M 1|.12516/0|.14312/0|.18717/0|
| Chest_Slim |Chest_Slim 1|Chest_Slim 1|0/0|0/0|0/0|
| Shoulder_Slim |Shoulder_Slim 1|Shoulder_Slim 1|0/0|0/0|0/0|
| Chest_M |neutral (Chest_L 0)|Chest_M 1|1.39164/0|1.55321/0|1.93658/0|

All B underlying native body and actual source garment vertices exact original P; A exact 2/4. A Spine_M has three exactly equal best skin-only native samples; A Chest_M 22 exactly equal best unique native hypotheses including neutral; B exact-best unique each four. All real 20 held source views qualified, B20/20 actual RGB byte-exact, A10/20 exact. Mean held skin IoU .999985→1; garment .998830→1; overall observed foreground .999449→1. A Chest_M despite a real hidden source shape error has held skin IoU1, garment .995835, and no actual pixel-mask difference in held -90° while actual +45° garment XOR145 pixels vs B0. Thus very high visual similarity does not necessarily give the correct hidden body. The physical difference is subtle on ordinary rendered boards (source-safe compact difference witness from actual held RGB, no shape/scale exaggeration).

### Measurement ambiguity is separate and fails count criterion
The declared practical one-pixel-area tolerance: per view exact observed mask XOR count ≤ that source mask internal boundary-pixel count (erosion of original actual RGB mask, then 2px inset). A uses both actual skin views, B also both actual garment views. Not captured noise or perturbation, a descriptive finite hypothesis tolerance. A all141 unique native candidate geometries plausible on every source case. B near sets136,17,138,134 respectively; mean106.25. Only Chest_Slim ≥25% reduction (141→17), fails at least half (1/4). True hidden RMS worst over plausible cases:
| source | A/B near worst hidden RMS mm |
|---|---:|
| Spine_M | 2.08692/2.08692 |
| Chest_Slim | 11.10096/5.84714 |
| Shoulder_Slim | 2.76960/2.76960 |
| Chest_M | 7.51309/5.35683 |

Mean worst bound5.86764→4.01513mm (31.57% reduction), passes criterion≥20%; full practical ambiguity gate nonetheless fails. No tolerance change after held, no synthetic observations, no robust unique shape inference claim.

Extra read-only postfreeze source visibility attribution receipt ab73a48… makes hiddenness more precise: under same two source view crops, actual body-only ray winners (no body-only image saved) reveal 79 of229 unobserved Spine_M active V, 1245/1543 Chest_Slim, 9/173 Shoulder_Slim,143/293 Chest_M. Others absent from sampled winning faces even when garment omitted (self-occlusion/crop/view sampling). This is an independent descriptive attribution from actual source geometry, not a new fit or gate. Do not attribute all hidden rows to clothing.

### Physical / absolute and timing
Per-case gates: correct family and weight error≤.05; true active and unobserved body RMS≤1mm, union≤.5mm; garment true moved RMS≤1mm & p95≤2mm; new held >=3 both yaw signs and mean actual three masks IoU≥.98; zero novel strict/degenerate and exact outside binding. A2/4, B4/4 passes; A Spine_M fails strength, A Chest_M fails family/strength, geometry and garment while visible held passes. B five comparative exact-point gates pass, regardless separate ambiguity failure. Actual original native rig / binding via prior exact source extraction. Diagnostic rest, native local Spine X20°+Chest X10° bend and Spine Z15°+Chest Z10° side, same actual source and candidate skin weights; exact rest LBS 1.16e-12mm max deviation, 9440 affected-body/torso faces tested vs all20238 source triangles. Actual original 12 source diagnostic states each inherit body self19/garment self10, body×garment0, degenerate0. A and B no added contact IDs or degenerate, exact outside native dictionary support even posed. No source absolute self-contact-free or continuous swept/engine/export certificate. Actual shared fit13.6422s, renderer13.1266s, actual evaluation44.0366s CPU. No human timing claim.

## Practical conclusion
With a known *matching* native garment/body parameter prior and calibrated views, use visible garment boundaries instead of fitting a bare body to a dressed silhouette. A hidden actual torso parameter can be absent from visible skin cues while garment carries real shape evidence. Verify actual hidden shape and garment separately; a nearly identical output silhouette is not enough. Even this ideal source-known setup retains major plausible parameter uncertainty at one-pixel-area tolerance, so do not claim arbitrary body reconstruction or suggest forcing the body to match a loose garment.

One executed current [experiment.ipynb](experiment.ipynb), actual source/held/difference boards, frozen ordinary source RGB and scalar native source evidence; no raw source P/I/UV/J/W arrays, target or candidate P or textures included. Source original direct code plus explicit path adapters only, exact source SHA receipt. Optional authorized private replay uses existing exact original native source archives beneath SOURCE_ROOT/private; run python replay.py SOURCE_ROOT CANONICAL_REPO NEW_PRIVATE_OUT. Code reads original artist data, outputs remain private.
