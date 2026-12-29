# Q9/e75 — Functional native hip pivot from equal observed material budgets

**6/7 strict reject with strong source observability evidence.** Equal 18 genuine native 3D material observations per arm, actual source single-pose pivot equation rank2 vs multi-pose rank3. Actual original pivot line is only .02154mm from true author joint; B uniquely identifies point with .18754mm actual error. A's closest-to-shared-source-prior representative happens to be strong1.10884mm despite ambiguity, so B actual absolute gain .92130mm misses required3mm (though >50% relative). Distinguish mathematical identifiability from guaranteed large geometric improvement. No source rig/mesh edit or detector claim.

![Actual original Pilot native source motion and projected known material observations](actual-native-observation-board.jpg)

## Actual source, assumptions, and comparison

Original user-owned Pilot R212 native GLB SHA debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede, actual author native source Legs/0 geometry and original authored actual Walk, Run, Jump_Land, Stroll, Jump_Start. No synthetic poses, private raw source unchanged. Functional fixed hip pivot in original neutral 3D frame. Oracle exact original pure own-group weights identify rigid material source groups pelvis6605 original raw/4543 physical and left thigh5755/3783. True original material IDs known from native source (full known native geometry, may be visually occluded, not RGB/video feature correspondence). Source true original author joint location withheld from estimator. Actual source prior uses only neutral pure-owner geometry nearest opposite-owner 5th percentile pairs (418), not actual source joint or mixed W. Actual source prior error against held author pivot is large67.57mm, but along A ambiguous axis the nearest-prior projection is fortunate.

Actual source training prequalification: deterministic nine spatially spread original homologues per group; first3 non-collinear, source 3-point second singular101.7/120.1mm. Actual source relative rotations measured from known material correspondences in genuine source Walk .20, Run .42, Jump_Land .11 are35.325/37.203/41.353° with varying axes. Same actual source positions rounded to nearest .1mm (measurement precision, not artificial noise). Actual source pure rigid fit unquantized positions essentially exact; quantized source rigid fit max≤.081mm.

- A: nine true source landmarks per segment in one strongest native actual pose (18 measured posed material 3D points /54 scalar coordinates).
- B: three true source landmarks per segment in each of three genuine native source poses (same18 points/54 scalar observations budget).
- Both same exact source neutral material P and source prior, no source target pivot coordinate/transforms in input. Kabsch rigid transformations from measured neutral+posed material points; R=R_pelvis^T R_thigh, t=R_pelvis^T(t_thigh−t_pelvis); common pivot equation (I−R)p=t. Same SVD rank cutoff. Rank2 A reports unbounded ambiguity line and nearest common prior conditional representative (not unique). B rank3 qualifies unique point if source condition≤20. Actual native input source-only acquisition and standalone estimator freezes before inspecting source true origin/joint or held material poses.
- Evaluate five fresh actual original authored source motion subframes: Walk .67, Run .12, Jump_Land .36, Stroll .35, Jump_Start .37. Independently recover true material transforms using identical measured 9 points per segment and .1mm rounding, transform each predicted neutral pivot between actual observed pelvis and thigh rigid motion, compare actual original author joint center world and probe gap. No goal of physical cloth/rig optimization or animation source generation.

![Actual source-relative zoomed conditional line and unique point](actual-pivot-ambiguity.png)

## Actual measured result

| Source truth measure | A one pose | B three poses |
|---|---:|---:|
| Observation count actual posed 3D material points | 18 | 18 |
| Pivot equation rank | 2, ambiguous | 3, unique qualified |
| Smallest singular value | ~7.40e−16 | .131891 |
| Qualified subspace condition | 1.000 | 8.554 |
| True original source rest center error (A conditional) | 1.108841mm | .187540mm |
| True author rest point distance to A ambiguity line | .021537mm | n/a |
| Same actual observations fullprecision vs rounded point shift | .023720mm (conditional) | .187540mm |
| Five actual held true original center RMS | 1.114944mm | .191839mm |
| Five actual held center max | 1.132249mm | .205233mm |
| Five actual held two-segment probe gap max | .127296mm | .142745mm |

![Actual source matrix conditioning and real held probes](actual-metric-chart.png)

G1 exact equal source observation count and actual original rigid max residual≤.15mm PASS; G2 A explicitly ambiguous rank2 and B rank3 with σmin≥.1/κ≤20 PASS; G3 true author pivot A line≤2mm and B unique rest point≤1.5mm PASS; G4 true rest B gain≥50% AND≥3mm compared to A conditional point FAIL (83.09% but only .92130mm); G5 actual five held source probe center/gap PASS; G6 true same material fullprecision vs .1mm-rounded B shift≤1mm PASS; G7 independent actual ordinary stock GLTFLoader/Mixer r179 native source all34 original owners and29 native clips, 8×18 genuine source native material point world position parity max .000044055mm PASS. Original source mesh/rig/native clips unchanged; no new model exported. This establishes source-dependent functional pivot identifiability from genuine multi-axis rigid material motions, **not** a broad large-error improvement, automatic joint detector, new rig quality or arbitrary character motion accuracy. Source full actual held probe evaluation .444s, source-only qualification <1s. Captured source actual stock views use projected known 3D marker overlay (orange pelvis/blue thigh; filled B3 per group, additional hollow A at single pose; held ring overlays true and two inferred centers), may lie behind opaque garments, no visibility or artistry inference. No after-held retune.

Source actual source original binary/geometry/texture/weights and private point measurement arrays/true pivot coordinates remain private. Source-safe original code, source-derived non-raw numerical results and source actual rendering figures. Presentation-only fix changed final chart key/wording after score; source results/estimator/evaluator unchanged.
