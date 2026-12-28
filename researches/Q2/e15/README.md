# Q2/e15 — Chin, jaw underside and neck of a computed head

**Status:** active; faults listed, first fix in preparation.

**Question.** How should the head surface that was computed from pictures end at the chin and pass into the neck, so that it holds up from below, from the side and from behind?

![Marked faults of the first computed heads](before.png)

The heads of [Q7/e4](../../Q7/e4/experiment.ipynb), painted by [Q10/e4](../../Q10/e4/experiment.ipynb), drawn by Three.js from their exported GLB files.

**Cause, as far as it is known.** The pictures were cut at chin height before the fit, so the neck in them was never used. The surface is one distance per direction from a point inside the head. The underside of the jaw and the wall of the neck run almost along those directions, so a small error in distance moves the surface a long way, and the cut plane slices it at uneven heights (1, 2, 3).

**Arms.** Same pictures, angles and paint for all.

1. Current surface, cut at chin height.
2. Current surface, with the pictures cut lower so that the neck is included.
3. Head and neck solved as two forms: a closed head surface that also gets the underside of the jaw, and a leaning tube read from the neck rows. They are joined along one ordered loop with a rounded transition.

**Measures.** On two sample heads with a known neck: distance to the true surface in the jaw, chin and neck area, and on the rest of the head, which must not get worse. On Pilot, Manju and Willow: outline error on frames that were not used, at chin and neck rows. For every file: folds, crossings, open edges and sharp steps in the area after reloading.

**Also handled here, if the cause turns out to be in the head surface:** step across the face at brow height and pinched temples (4, 5), lips missing in profile (6), dark spot on the crown (10), spike in the nape shadow (9). The broken mouth line (7) and tilted front picture of Manju (11) are paint and source problems and are checked in [Q2/e16](../e16/README.md). Real ears (8) are Q2/e14, [issue 9](https://github.com/realTaki/animake/issues/9).

No result yet.
