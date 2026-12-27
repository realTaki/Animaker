# Manju: explicit anatomical topology and portable morphs

This structure milestone is independent of a claim of exact identity.
The previously frozen direct/dense skin remains available unchanged.
It is extended by an actual editable connected quad cage, not by eye,
mouth and ear artwork laid on an unchanged ball.

* Start from the reviewed 433-vertex coarse cage and its first subdivision.
  Replace two 63-quad regions by actual orbital annular patches with
  four nested rings, two open physical apertures and a recessed return.
  In the same connected skin, replace a small mouth patch with a
  four-ring lip slit and a recessed oral cavity volume behind it. Replace
  both ear regions with real root/helix/inner fold/concha rings and
  connected cap geometry. The ear edge pigment is derived from actual
  three-dimensional edge rings; it is not a view-facing plane.
* The actual role control cage is `head-semantic-low.json`, 2,142
  vertices and 2,104 faces. `head-semantic-positions.mjs` is the actual
  authored refined XYZ asset (Float32 little endian), on the deterministic
  subdivided topology. It has 8,494 vertices, 8,368 quads / 16,736
  triangles. Outside the new local regions 6,156 previous authored
  positions are restored by topology identity; the accepted head and
  neck shape are not rebuilt from scratch.
* The head is one connected component, consistent winding, no
  non-manifold edges; four regular open boundary loops (96 neck base,
  64 left orbit, 64 right orbit, 32 mouth). The two actual closed eye
  volumes each have 1,226 vertices, 2,448 exported triangles, no open
  edges and a physically recessed thickness 0.045 H. The dark inner
  mouth is a separate volume behind actual open lips, not a dark
  decal or one welded closed mouth/face ball.
* Pose controls are explicit geometry deltas on the neutral authored
  asset, stable topology and labels. At the tested half-lid control
  0.28, the aperture height changes from 0.1065 H to 0.0436 H while
  width remains 0.2284 H. The physical eyes remain identical geometry,
  slightly retract along the fixed anatomical axis with the expression,
  and the lid surface solves local eye-volume depth clearance. Mouth
  control 2.0 changes opening height 0.00930 H to 0.01854 H. All
  tested poses share the same skin index hash
  95ac0c74a8ef748c69c1d2f8739834337d08b471cdc5e4cf3515e9a97a4c4de9.
  Near-closed at 0.10 retains a small visible slit; full eyelid contact,
  speech shapes and skeletal body rigging are future work.

## Reproducible acceptance

In all of the 32 previously calibrated observed frames (22 fitted, 10
independent angular holdout, 23/36 occupied 10° bins), actual WebGL
full visible head skin edges retain nearly the same alignment. Previous
dense skin vs new semantic structure:
fit 1.7845% vs 1.8172% H; held 1.7975% vs 1.8159% H. The small
residual increase corresponds to ~0.17/0.10 original source pixels,
not a new silhouette improvement. This is structural progress, not an
identity match. Excluded angular bins remain unobserved, including
roughly +15°–70°; the independent canonical +40° render is a model-only
turntable inspection. Real reference feature overlays at frame 44
(-38.6°) and frames 86/90 (+84.3°/+85.5°) reveal the ear is still rearward
and slightly high, concha fold too simple, and brow/neck differences.
The source is an AI-generated sequence; missing or inconsistent
observations must not be treated as true geometry.

The portable GLB export has four actual morph targets on 28 affected
mesh primitives: blinkHalf, blinkNear, mouthSmall, mouthWide. Actual
Blink and Mouth animation clips drive all 28 channels, including face
skin, ink, eye-volume retraction and the internal oral cavity.
Independent GLTFLoader read-back reproduced all base positions,
indices and morph deltas exactly, and AnimationMixer drove all targets.
Standard glTF has no BackSide material option: an earlier experiment
rendered a solid black inverted hull despite correct deltas. The
portable exporter now physically reverses the one BackSide shell's
index winding and normals and writes a standard FrontSide material,
without changing the primary skin. Actual GLTFLoader-only WebGL
captures validate five expression states from 0°, 40° and 75° and the
exported animation. The tested GLB is 5,363,872 bytes, SHA-256
1eb9751ba48f00e781c1de8a28439c5e67b34844000e7160f85b10a00a823086
in this run. Generated GLB binary and third-party references remain
out of version control; export is reproducible from this source and
the explicit authored mesh assets.

## Run locally

    npm install
    node scratch/manju/tools/manju/check-semantic-base.mjs
    node scratch/manju/tools/manju/check-semantic.mjs
    node scratch/manju/tools/manju/export-semantic-cage.mjs /private/semantic-asset
    node scratch/manju/tools/manju/export-semantic-morph.mjs /private/semantic-rig
    node scratch/manju/tools/manju/build-semantic.mjs
    python scratch/manju/tools/manju/capture-semantic.py /private/semantic-preview
    node scratch/manju/tools/manju/build-calibrated.mjs
    python scratch/manju/tools/manju/capture-face-calibrated.py /private/bare.mp4 /private/dense-camera/dense-cameras.json /private/face-calibrated
    python scratch/manju/tools/manju/visible-feature-overlay.py /private/bare.mp4 /private/dense-camera/dense-cameras.json /private/face-calibrated /private/face-features
    node scratch/manju/tools/manju/build-morph-readback.mjs
    python scratch/manju/tools/manju/capture-morph-readback.py /private/semantic-rig/semantic-rig.glb /private/portable-preview

Python screenshot tools require Playwright, Pillow, NumPy, SciPy and
FFmpeg; use CHROMIUM_PATH for an installed Chromium executable where
the Playwright-managed browser is unavailable. The final morph viewer
imports only standard Three.js/GLTFLoader and no character generator.

The independent fixed-camera portable readback used exactly the same
600 × 600 viewport, physical framing and camera as the original renderer.
Neutral skin pixels are byte-identical at 99.9046%, 99.9419% and
99.9462% for 0°, 40° and 75° respectively. In all cases the 95th
percentile 8-bit RGB channel difference is zero and the mean maximum
channel difference is below 0.003. The clay view deliberately hides
decorative ink and pigment to reveal the same underlying solid
head, eyes and mouth volume; toon appearance is the normal presentation.
