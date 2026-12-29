# Q3/e6 — Fringe that covers the forehead without hiding the brow in profile

[Read the executed experiment notebook](experiment.ipynb).

**Status:** completed, **negative as a rule**: no fringe passes on both characters. The thin strip with temple locks comes closest, and needs the brow drawn over the hair, as the artists do.

**Observed problem.** In the [nine-revision Willow build](../../Q7/e1/experiment.ipynb) the fringe was painted on one puffy shell and cut out along the drawing. It worked from the front and moved cheaply. From the side the shell's thickness stood in front of the brow, and its lower edge read as the rim of a helmet. Raising the edge for side views reduced this but never showed the brow, in any revision.

**Question.** At similar cost, which fringe keeps the front drawing *and* shows forehead and brow between the locks in profile?

**Arms.** (1) painted cut-out shell; (2) the same shell with a yaw-dependent lower edge; (3) separate tapered locks from [`swept-ribbon`](../../../base/neutral-study/swept-ribbon.mjs) or the [e4](../e4/README.md) solver; (4) a thin painted front strip plus separate temple locks.

**Measures.** On held 30°, 60° and 75° views: visible-brow fraction against the reference, lower-edge contour error, frame-to-frame jump during a slow turn, triangles and authoring time. Use Lumine or Ningguang for known geometry and Willow for the unknown case.

## Result

![Drawings and the four fringes](comparison.png)

Shares are of the brow's full width at that angle. Edge errors are percent of the crown-to-chin height.

| Character | Arm | Edge, front | Edge, held (mean) | Brow seen at the two side angles | Largest jump per 3° | Triangles | Hand-placed points | Fails on |
|---|---|---|---|---|---|---|---|---|
| Willow (asked: 0.13, 0.11) | 1 painted shell | 1.3 | 5.6 | 0.08, 0.27 | 0 | 8,668 | 0 | brow |
| | 2 sliding edge | 1.3 | 4.2 | 0.12, 0.36 | 2.3 | 8,668 | 0 | brow, jump |
| | 3 separate locks | 2.1 | 9.9 | **0.65, 0.85** | 0 | 11,236 | 98 | edge |
| | 4 strip and temple locks | 1.3 | **2.7** | 0.10, 0.09 | 0 | 9,711 | 28 | brow, by 0.03 |
| Pilot (asked: 0.31, 0.48) | 1 painted shell | 0.7 | 4.3 | **0.37, 0.58** | 0 | 9,106 | 0 | nothing |
| | 2 sliding edge | 0.7 | 6.1 | **0.62, 0.90** | 2.3 | 9,106 | 0 | edge, jump |
| | 3 separate locks | 2.4 | 4.9 | 0.42, 0.27 | 0 | 12,356 | 130 | brow, front edge |
| | 4 strip and temple locks | 1.0 | **3.8** | 0.38, 0.26 | 0 | 10,896 | 60 | brow |

- **The drawings do not show the brow through the hair. They draw it on top.** At the side angles 70% to 83% of Willow's brow is drawn, but only 16% to 18% has skin on both sides; the rest crosses the locks. Pilot's is drawn whole (longer than perspective allows), and 44% to 68% has skin on both sides. No arrangement of hair can give the first number.
- **Distance from the forehead decides the side view.** The puffy shell stands about 30 units off Pilot's forehead (a tenth of the head) and slides across the face as the head turns: gaps that are right in front end up elsewhere. The strip lies 6 units off, so its gaps stay where they were drawn. It has the lowest held edge error on both characters: 1.6 and 1.4 at Willow's two side angles, against 4.3 and 5.5 for the shell.
- **Much brow is not the same as a good fringe.** Willow's separate locks free 65% and 85% of the brow by standing out like a visor, which bares the forehead: the worst edge of all. They are traced on two panels that disagree with the turntable, and only at the front do they match.
- **Sliding the edge with the camera** frees the brow but moves the hair on the head by 2.3% in one 3° step, more than twice the limit, because the rule works in sixths. A smooth rule would remove the step, not the slide itself.
- **Views disagree.** Pilot's profile puts the gap at a depth where the front view has hair, and one place would lie inside the skull. A fringe can follow the front or the profile there, not both.

**Practical rule.** Cut a thin strip along the front drawing, lay it close to the forehead and let it leave the skull only toward the crown; add separate locks at the temples, where the side view shows edges. If the style calls for brows over a fringe, try a brow-only material composite (depth offset or stencil), as illustrated in the last row. That row is an inference from the drawings, not a tested arm: any fringe would pass the brow test that way. It should be limited to the brow line and to the fringe in front of it, and switched off where the head itself, a hand or a hat hides the brow; none of this was tested, nor any engine's depth settings.

**Limits.** Two characters, drawings only; no true 3D hair was available to check depth. Edges and brows of the drawings were read by hand, once, by the agent that built the arms, to about 2 units. Angles are read from eyes, nose and ear and can be off by several degrees; sideways slides reached their 12-unit limit in 16 of 32 comparisons (once for the strip), so the larger edge errors are partly placement. If the brow share is taken from the drawn brow's own length instead of its full width, the same arms pass and fail. The heads are bald heads with painted ears, and nothing here simulates the fringe.

**Correction after the first scored run.** That run showed a front-edge error of 2.5 for Willow's cut shells, which are cut along that very edge. Colour alone had lost two slits in the drawing. The hand-read front edge now cuts them, and Pilot's right temple lock, wrongly mirrored from the left, got its own trace from the front panel. Only the front panel was used. No arm passed on both characters before or after; the strip still had the lowest held error on both.

## Run

```bash
python researches/Q3/e6/run.py                    # about two minutes on a CPU, four cores
```

Needs numpy, scipy, Pillow, opencv-python-headless and Node 22. All numbers: [result.json](result.json). A second run gave the same numbers. The shared drawing and scoring code is in [e8](../e8/scene.py).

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

## Actual native source follow-ups (same e, scalar-only)

The original drawing experiment remains negative. Three separate actual native follow-ups and a prospective qualification STOP test whether physical opacity/visible owner observations and identifiable individual sections help:

- [Carlotta actual opaque local patch](carlotta-native-brow/README.md): held brow balanced accuracy .801→.825, below +.05 comparison gate; both2/7 absolute, B4/6 comparative; local geometry/intrashell failures.
- [Kimi independent native leaves](kimi-independent-leaves/README.md): true mean source surface RMS .900/.923 mm, both5/7; B4/6, 18 new internal pairs despite fewer total external contacts. Actual source-only fused Carlotta/CC0 Akane chart abstentions preserved.
- [Fourth-view paired-lens admission](kimi-fourth-view-qualification/README.md): one real extra view112.5°, shared two-leaf family fails qualification. No candidate or held fit.
- [Kimi single leaf78](kimi-lens78/README.md): separately qualified lens with exact fixed leaf76 context; true RMS .811→.584 mm, B7/7 vs A6/7 absolute source-relative, 4/6 comparison. Held visible owner .923→.902 and source-existing contact category fail comparative noninferiority, still52 real source-existing external pairs.

Use the [same executed reader](experiment.ipynb), exact original aggregate receipts, protocols and scalar charts. Actual restricted source attribution in each author report; source/derived images, mesh and observation coordinates are not distributed. This is not a whole-groom art/physical qualification or proof of general lens superiority. [Archive lineage](native-followup-lineage.json).
