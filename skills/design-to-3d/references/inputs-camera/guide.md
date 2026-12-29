# Reference inputs and camera registration

## 1. Turn the design into usable references

- Identify proportions, style, moving parts, and distinctive features from one or two design images. Note which details are clearly visible, inferred, or conflicting across drawings.
- Generate matched multiview keyframes with consistent rest pose, lens/projection, framing, scale, and neutral lighting: front, ±45°, both profiles (±90°), both rear three-quarters (±135°), and back (at least 8 distinct orientations), plus close-ups of occluded parts (ears, eye sockets, hair layering). For heads, a neutral bald pass and a styled-hair pass are usually easiest to fit separately.
- Optional: condition a slow, single-direction 360° turnaround on the registered keyframes. Supply matched per-view **camera-space normal maps and relative depth maps** when available from the designer or an image generator. Match original framing, pose, masks and view identity. Normals encode local surface orientation; depth encodes position/order along a view ray. Give each map an explicit channel/sign convention and depth gauge; use the original RGB views as the alignment anchor, then check reliability before combining these complementary constraints: `python base/fit/guidance_maps.py normal MAP.png --panels 3 --whole --check` finds colours that are no directions and swapped or flipped channels. See the [registered guidance-map input contract](../../../../tasks/README.md#registered-guidance-maps), [actual normal integration Q2/e9](../../../../researches/Q2/e9/experiment.ipynb) and [paired depth/normal study Q2/e12](../../../../researches/Q2/e12/README.md).
- **Common pitfalls to catch early**: AI multiview sheets and videos frequently mirror or repeat one side (e.g., 315° duplicating 45°), reverse rotation direction, drift in focal length/head scale, or hallucinate rear skull thickness on an open shell. Use nose direction, ear identity, and asymmetric bangs/accessories to detect flips and duplicate panels before fitting. A mirror-versus-direct outline comparison is a useful quick clue for two truly opposite orthographic views of the same rigid pose; confirm side identity with the visible features across the sheet, and retain ambiguous cases. For a quick first test, run `python base/qa/opposite_views.py SHEET.png --a x0,y0,x1,y1 --b x0,y0,x1,y1` on each pair of panels 180° apart.

## 2. Register cameras and separate evaluation views

- Establish explicit conventions upfront: units, handedness, forward/up axes, rest transform, and projection (orthographic vs. perspective).
- Estimate shared scale, origin, and camera angles from stable visible features across views. Keep pixel aspect ratio and relative feature proportions fixed, and compare baseline vs. candidate under identical camera registration so shape changes stay distinct from camera shifts.
- For a regional crop, carry the crop offset through the original camera projection; a separately zoomed close-up gets its own calibrated gauge. Compare the previous bind and representative pose alongside the new bind at the same framing. Keep translation-only probes separate from official residuals, and preserve previously inspected source angles as regression evidence. See the [three-role matched review observations](../research/three-role-retrospective.md#1-use-one-camera-gauge-and-measure-the-feature-that-is-changing).
- Before fitting, set aside whole contiguous angle ranges with guard bands on either side. These reserved views give an honest check of how well the shared shape generalizes. Previously inspected angles remain useful as regression checks. [Q1/e1](../../../../researches/Q1/e1/experiment.ipynb) shows why independent source evidence matters before accepting a camera correction; [Q1/e4](../../../../researches/Q1/e4/experiment.ipynb) tests confidence weighting and boundary support on genuine generated views.

## 1. Setup and reference hygiene

- Record basic run metadata: reference files used, camera/projection convention, units/axes, pose state, and command/seed so good rounds can be reproduced.
- Keep raw reference inputs separate from derived masks, fits, and renders.
- Register views with a shared scale and crop before comparing candidates. Reserve held-out angle ranges before fitting, keeping mirrored duplicates together in the same split.
- When every observation of a feature was needed to model it, report that the feature has no independent view coverage and aim to add a fresh angle.
- Set feature tolerances before editing, based on annotation repeatability, registration uncertainty, and intended screen size. Define the target gap or thickness range for each interface, along with any intentional contacts.
- Label occluded, cropped and uncertain areas as unknown so the comparison uses genuinely observed background.

## Normal and depth cue reliability
[Q2/e9](../../../../researches/Q2/e9/experiment.ipynb) establishes actual generated multi-view normal integration gains with known cameras, labels and masks. [Q2/e10](../../../../researches/Q2/e10/experiment.ipynb) shows why a coherent contour base precedes local relief; both primary tests reject. [Q2/e12](../../../../researches/Q2/e12/experiment.ipynb) finds generated grayscale depth degrades actual known-source metric depth, while nine real role guide pairs coarsely align but eye gradients often conflict. Use low-frequency, visible orientation and relative depth ordering as confidence-weighted evidence, calibrate scale/shift with dependable geometry, and inspect the optical/occluded regions separately.

For relative depth, consider a purpose-built local estimator rather than an image generator painting grayscale. [Q2/e12](../../../../researches/Q2/e12/experiment.ipynb) tests actual fixed-source Depth Anything V2 Small CPU: about 72% lower observed/near-held error than ImageGen on common support; the joint normal/depth arm misses its separate ≥10% benefit. Use reliable calibrated geometry to estimate the relative gauge, then weight support by observed alignment and region confidence. Its 99 MB optional model and ~2 s CPU calls are a practical starting point for one visible-surface cue, not a general metric depth or full-head solution.

Separate **metric depth** (camera-plane position in a fixed unit/gauge) from **ordinal depth** (which visible sample is nearer). In the actual Akane fixed-budget [Q3/e16](../../../../researches/Q3/e16/experiment.ipynb), true observed native depth improves target placement with held views; one generated absolute map and a pinned local relative estimator fail metric admission (MAE37.27/34.39mm, p9076.83/104.28mm, on respective qualified support domains). The covered-pair ordinal diagnostics differ: same-lock order at ≥5mm true separation C80.47% / D68.19%, target↔context at ≥10mm C85.31% / D92.47%. Neither estimated map led to a 3D fit. Treat these cues as observations with measured uncertainty; use reliable multi-view/native anchors for scale and occlusion, then independently test any revised surface.

## Staged visual preparation and deterministic part extraction

Start from a single accepted registered source anchor; reserve each intermediate artwork's framing, feature identities, source visibility and raw output. Compare a one-shot requested semantic sheet with any staged route on the same anchor and requested final schema. [Q5/e5](../../../../researches/Q5/e5/experiment.ipynb) measures eight actual generated outputs on Willow and Manju: one versus three calls per role, five→six independently rated visible contradictions, and worse matched visible landmarks overall. The staged Manju eye-side cue improves, but extra calls alone do not preserve the design. Choose further generation when a particular visible feature actually benefits; check shared pose/scale and the side/part identity of each intermediate. Use deterministic extraction with isolated payload regions and explicit labels/masks before treating a layer as a geometric observation. Inspect title and background glyph leakage, alignment and alpha separately; the measured nominal raw pupil-proxy contamination illustrates why an observed mask ratio needs segmentation qualification. Keep hidden or conflicting features unknown until a reliable additional reference clarifies them.

For an exact role handoff, [practitioner layered modeling](../../../../references/practitioner-layered-modeling.md) describes freezing the current reference/version, selecting which original view governs each feature, tracing named edge stations, and weighting only credible views. Source-generated side/back fill is an uncertain observation; use independent actual views as available rather than equating a coherent sheet with known geometry.

**Feasible depth is distinct from observed depth.** Use [visual_ray_intervals](../../../../base/fit/visual-ray-intervals.md) with a calibrated perspective ray, justified bound and qualified whole-target masks to inspect discrete depth ranges, broad/disjoint/empty support and explicit narrow-interval status. The exact prior e25 observation replay matches all60 ray intervals, yet original combined rail support17/30 and19/30 missed24/30. Keep feasible intervals as uncertain support, complement them with actual independently visible depth/identity, and defer geometry on unsupported rails.

**Compute dense visible observations from a registered turn.** The optional [video-depth CPU operators](../../../../base/fit/video-depth-measurements.md) use adjacent forward/back optical flow with explicit training links/visible masks, guarded calibrated ray intersection, and local raw visible-depth support. They complement the existing visual-cone interval check; neither smooths missing observations into asserted depth. Exact actual e24 parity reproduced selected observed cloud samples and both rail query supports, yet only16/30 and17/30 direct rail stations qualified. Compare actual source-visible support and independently qualified feature identity before fitting a hair surface.

**Separate source face-camera coherence from actual feature-point coherence.** Use homologous visible marks, not sliding occluding extrema; qualify scale/yaw and residuals, label obscured rows unknown, and withhold feature marks while clearly disclosing which frames already inform camera calibration. [Q1/e6](../../../../researches/Q1/e6/experiment.ipynb) on authentic user source films gives conditional Willow tip and local curve support: actual held source projection5.28/1.09px vs prior native terminal85.42/103.66px, same-endpoint visible path straight7.813→quadratic1.016px. But actual Pilot face camera1.506px RMS coexists with both terminal fixed 3D fits failing10.886/15.010px train RMS; good camera/ray conditioning does not certify same material feature or rigid source. Keep rejected XYZ absent; horizontal post-gate diagnostic is an independent future hypothesis. Treat eye-relative scale/depth intervals and camera-label sensitivities as conditional rather than known metric truth. Re-register the source gauge against a new role carrier and validate source and native geometry separately.

### Use an independently stable cue when the observed shape changes

Qualify a well-supported ordinary visible RGB feature whose source geometry/pigment stays stable despite the proposed shape edit. Compare its inferred camera to a competent full-contour method using the same known neutral source, fixed scale/pitch/center, candidate bank and source observations, then freeze the camera before the shape solve. [Q1/e7](../../../../researches/Q1/e7/experiment.ipynb) on two actual Akane native ear endpoints finds both whole-outline and stable red optical cue recover all six actual unknown source yaws and exact ear shapes on the qualified search lattice. Both model gates and conditional relative noninferiority pass; stable cue is a useful independent check or fallback, not a proven accuracy gain over outline. Test cue eligibility, changing expression/lighting/drift and genuinely independent camera conditions separately. [Measured RGB cue helper](../../../../researches/Q1/e7/rgb_camera_cues.py).


### Separate camera-family error, shape residual and local identifiability

When calibrated image observations are consistent with a genuine native source, compare plausible projection families under the same known physical/head gauge. [Q1/e8](../../../../researches/Q1/e8/experiment.ipynb) shows actual perspective B improves joint held silhouette .88472→.98769 and red optical cue .64503→.93415, but true underlying shape is already nearly exact, one B blink adds4 new strict IDs and another fitted distance differs21.86%. Evaluate actual shape with a shared calibrated camera and joint appearance independently; local full rank and a narrow sampled basin are not global identifiability. Preserve camera gauge and qualify visible detail before committing editable geometry.


### Distinguish camera chirality and native semantic attachment side

When a known asymmetric part and camera sign could both vary, jointly evaluate local RGB/contour and independent semantic side landmarks under qualified observations, separating wrong-yaw candidates from opposite-side candidates at the same yaw. [Q1/e9](../../../../researches/Q1/e9/experiment.ipynb) actual CC0 Akane eight signed source views with known magnitude: local A already identifies all8 unique, independent known hairpin anchor B available5/8 with3 local fallbacks; both exact source placement and five fresh held images. Wrong-yaw margin improves but same-yaw opposite-side nearest rival stays at paired margin .057846, no further ambiguity. Choose an independent qualified marker when actual local sign support is weak; sample-visible cue confidence is not arbitrary image mirror correction or global camera identifiability.

### Qualify local semantic conflicts with genuine positive evidence

Use coarse 3D visibility to distinguish apparent side changes/occlusion from
identity contradictions, while independently checking the actual visible
semantic cue and its location. The original
[Q5/e1](../../../../researches/Q5/e1/experiment.ipynb) Fischl coherent-negative
stage passed four gates (false flags 6→0 on 30 known coherent observations).
The appended known-source GirlA semantic-positive check is separate and
rejected four of eight gates: A1 detects 2/5 known positives, B detects 1/5,
despite fewer false flags in ten native coherent controls. One nominal pixel
overlap at 210.599px centroid separation spuriously satisfied any-overlap
acceptance. Use source-confirmed positive examples and coherent controls
separately; test meaningful localization and cue identity rather than
treating any overlap as consistency. Keep unknown labels unscored, and
report AI-domain precision as unavailable when there are no eligible
same-domain negatives. This evidence does not qualify a replacement decision
rule or establish real physical mirror/chirality or geometry correction.
