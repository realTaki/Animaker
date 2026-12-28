# Q4/e1 — Acceptance in motion, not only in the rest pose

**Status:** planned.

**Observed problem.** In the [nine-revision Willow build](../../Q7/e1/experiment.ipynb), the revision with the best rest-pose contour score was rejected as soon as the head tilted: the jaw line broke under the ear, the neck looked like a peg, and the profile mouth became a notch. The four-view overlays could not show any of it.

**Question.** How small a set of posed close-ups catches the failures a reviewer sees in the finished animation?

**Design.** On Pilot, Manju and Willow, compare (1) rest-pose overlays only, (2) rest pose plus a fixed pose set (head pitch ±20°, yaw ±60°, roll ±15°, arms raised, deep crouch), and (3) the full animation reviewed at 2 frames per second. A reviewer who cannot see which arm is which lists visible defects in the final animation; each arm is scored on how many it had already flagged, on false alarms, and on review time.

**Success.** Arm 2 finds at least 80% of the defects found by arm 3 with no more than 12 images per character.
