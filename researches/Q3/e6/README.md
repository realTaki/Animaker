# Q3/e6 — Fringe that covers the forehead without hiding the brow in profile

**Status:** in progress; protocol below fixed before the first scored run.

**Observed problem.** In the [nine-revision Willow build](../../Q7/e1/experiment.ipynb) the fringe was painted on one puffy shell and cut out along the drawing. It worked from the front and moved cheaply. From the side the shell's thickness stood in front of the brow, and its lower edge read as the rim of a helmet. Raising the edge for side views reduced this but never showed the brow, in any revision.

**Question.** At similar cost, which fringe keeps the front drawing *and* shows forehead and brow between the locks in profile?

**Arms.** (1) painted cut-out shell; (2) the same shell with a yaw-dependent lower edge; (3) separate tapered locks from [`swept-ribbon`](../../../base/neutral-study/swept-ribbon.mjs) or the [e4](../e4/README.md) solver; (4) a thin painted front strip plus separate temple locks.

**Measures.** On held 30°, 60° and 75° views: visible-brow fraction against the reference, lower-edge contour error, frame-to-frame jump during a slow turn, triangles and authoring time. Use Lumine or Ningguang for known geometry and Willow for the unknown case.

## Details fixed before the first scored run

**Characters.** Willow and Pilot, on their bald heads from [Q7/e3](../../Q7/e3/run.py) at commit `5b8a898`. Lumine and Ningguang are not used: their files may not be stored here and are not available to this run. So **no arm is checked against true 3D hair**; the reference is drawings only.

**Reference.** Built from the 0° and 90° panels only. Held: Pilot's [sheet](../../../tasks/pilot/inputs/views/head-with-hair/head-eight-view.png) at 30°, 60° and 75°, and three frames of Willow's [turntable](../../../tasks/willow/inputs/turntables/willow-gemini-turntable-silent.mp4) nearest to 30°, 60° and 75°. Pilot's "60°" and "75°" panels are drawn almost as profiles (Q7/e3); angles are read from eyes, chin and ear and the read angle is used.

**Shared.** Head, hair behind the temples (the sheet of [e8](../e8/README.md)), material and cameras. Only the fringe changes, from the crown to the temples.

**Arms.**

1. Painted cut-out shell, as puffy as the profile drawing.
2. The same with the lower edge sliding with the camera, using the rejected build's rule: up by 25 units at the side when seen from the side, down by 16 at the temple when seen from the front.
3. Separate tapered locks, traced on the 0° and 90° panels.
4. A thin painted strip lying 6 units off the forehead, plus separate temple locks from arm 3.

**Measures**, at the held angles, for the eyebrow on the camera's side:

- *Brow seen:* share of the brow line not covered by hair. The drawings often draw a brow **over** the hair, so two shares are read from each: all that is drawn, and the part with skin on both sides. The second is what geometry can be asked for.
- *Lower edge:* mean height difference between built and drawn fringe edge across the visible face, in percent of the crown-to-chin height.
- *Jump:* largest change of the edge, measured on the head itself, between frames 3° apart; and the largest change of the brow share.
- Triangles, and number of values an author sets.

**An arm passes if**, on both characters:

1. at the read angles nearest 60° and 75° the brow share is at least 70% of the drawing's skin-on-both-sides share;
2. the front edge at 0° is within 2 points, and the held edge at most 1 point worse than arm 1;
3. no jump above 1% between frames.

The recommendation is the passing arm with the fewest triangles. If none passes, that is the result. Drawing the brow on top of the hair, as the artists do, is shown beside the arms as a material switch; it is not an arm, because it would pass the brow test whatever the hair.

**Added after reading the drawings and before any arm was scored.** The arms had been looked at, and their shapes corrected, on pictures without scores.

- *Read angles.* Pilot's panels marked 30°, 56° and 60° read as 21°, 55° and 85°; the one marked 75° reads as 89°, the same as the build view, so the 56° panel takes its place. Willow's frames 276, 308 and 322 read as 32°, 60° and 75°. The two side angles of rule 1 are therefore 60° and 75° for Willow, 55° and 85° for Pilot.
- *What the drawings show.* Measured against the brow's full width at each angle, the hand-read positions in [`drawings.json`](drawings.json) say how much is drawn and how much has skin on both sides. Rule 1 asks for 70% of the second.
- *Lower edge.* For each unit of width across the visible face, the lowest hair above the cheek. A sideways slide up to 12 units is allowed, because the turning axis of a drawing is uncertain; no vertical slide. The held edge is the mean over the three held angles.
- *Shape.* The outer shape comes from the 0° and 90° outlines of each character; the right side mirrors the left profile. Willow's locks are those of e8 (five in the fringe, two at the temples). Pilot's are seven in the fringe and two before the ears. A short cap closes the crown between the roots of arm 3.
