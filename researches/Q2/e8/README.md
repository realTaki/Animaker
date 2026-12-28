# Q2/e8 — Painted, view-dependent face features vs. fixed 3D features

**Status:** planned.

**Observed problem.** AI sheets rarely draw one 3D eye: the profile eye is a different drawing from the front eye. The [nine-revision Willow build](../../Q7/e1/experiment.ipynb) redraws eyes and mouth on the face texture as the head turns, which matched the sheet's front, oblique and side drawings closely but cannot be exported as a plain GLB. The repository's Willow uses fixed sclera, iris and lid geometry, which exports and blinks normally.

**Question.** How much likeness does fixed geometry give up, and can a few yaw-driven morph targets recover it while staying portable?

**Arms.** (1) fixed 3D optics; (2) texture redrawn per angle; (3) fixed optics plus yaw-driven morphs at 0°, 45° and 90°.

**Measures.** Signed eye-rim, iris and lip contour error at fitted and held angles, visible jumps in a 1°-step turn, blink closure at 45°, and appearance after reloading in a standard GLB viewer.
