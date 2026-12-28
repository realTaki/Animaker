# Reference inputs and camera registration

## 1. Turn the design into usable references

- Identify proportions, style, moving parts, and distinctive features from one or two design images. Note which details are clearly visible, inferred, or conflicting across drawings.
- Generate matched multiview keyframes with consistent rest pose, lens/projection, framing, scale, and neutral lighting: front, ±45°, both profiles (±90°), both rear three-quarters (±135°), and back (at least 8 distinct orientations), plus close-ups of occluded parts (ears, eye sockets, hair layering). For heads, a neutral bald pass and a styled-hair pass are usually easiest to fit separately.
- Optional: condition a slow, single-direction 360° turnaround on the registered keyframes. Supply matched per-view **camera-space normal maps and relative depth maps** when available from the designer or an image generator. Match original framing, pose, masks and view identity. Normals encode local surface orientation; depth encodes position/order along a view ray. Give each map an explicit channel/sign convention and depth gauge; use the original RGB views as the alignment anchor, then check reliability before combining these complementary constraints. See the [registered guidance-map input contract](../../../../tasks/README.md#registered-guidance-maps), [actual normal integration Q2/e9](../../../../researches/Q2/e9/experiment.ipynb) and [paired depth/normal study Q2/e12](../../../../researches/Q2/e12/README.md).
- **Common pitfalls to catch early**: AI multiview sheets and videos frequently mirror or repeat one side (e.g., 315° duplicating 45°), reverse rotation direction, drift in focal length/head scale, or hallucinate rear skull thickness on an open shell. Use nose direction, ear identity, and asymmetric bangs/accessories to detect flips and duplicate panels before fitting. A mirror-versus-direct outline comparison is a useful quick clue for two truly opposite orthographic views of the same rigid pose; confirm side identity with the visible features across the sheet, and retain ambiguous cases. For a quick first test, run `python base/qa/opposite_views.py SHEET.png --a x0,y0,x1,y1 --b x0,y0,x1,y1` on each pair of panels 180° apart.

## 2. Register cameras and separate evaluation views

- Establish explicit conventions upfront: units, handedness, forward/up axes, rest transform, and projection (orthographic vs. perspective).
- Estimate shared scale, origin, and camera angles from stable visible features across views. Keep pixel aspect ratio and relative feature proportions fixed, and compare baseline vs. candidate under identical camera registration so shape changes stay distinct from camera shifts.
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
