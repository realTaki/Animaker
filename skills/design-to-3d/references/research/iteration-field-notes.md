# Field notes: working from one AI sheet with a non-expert

Lessons from a nine-revision agent build of an animated Willow ([measured retrospective](../../../../researches/Q7/e1/experiment.ipynb)). Except where a measurement is linked, these are experience from one character, not tested rules. Whether they help another agent is planned as [Q7/e5](../../../../researches/Q7/e5/README.md).

## Before modeling

1. **Check opposite panels.** Run [`opposite_views.py`](../../../../base/qa/opposite_views.py) on each pair 180° apart. It found all five opposite-pair conflicts already noted by hand in the eleven sheets tested, but not a front-oblique labelled as a rear view, so also look for eyes or noses in "rear" panels ([evidence](../../../../researches/Q5/e2/README.md)).
2. **Settle left and right in words.** For each one-sided item (sword, bag, earring, parting) write "wearer's left" or "wearer's right" from the front view. A panel facing image right shows the wearer's right side. When a panel disagrees, ignore it for that part.
3. **Say which source owns what.** With both a sheet and a film, let one own shape and the other own pose, camera and expression. When they disagree on shape, such as a rounder face, ask once.
4. **Measure proportions as numbers.** Head count, shoulder, waist, hip, knee, boot top, cuff and hem, all in head heights. Our model looked plausible by eye at about 5.2 heads tall when the sheet was about 6.1.

## Every round

1. **Overlay before judging.** Render at the panel's angle with an orthographic or very long lens, then:

   ```sh
   python base/qa/sheet_overlay.py SHEET.png RENDER.png overlay.png --box 0.02,0,0.265,1
   ```

   It keeps one scale and one foot line on purpose. Stretching each view to fit hides proportion errors. [`panel_check.py`](../qa-export-tools/measured-steps.md#every-round-of-shaping) renders the GLB at the panel's angle itself and adds the numbers for rule 3.
2. **Overlay the inside lines too.** Outlines can match while eyes sit too low. Crop the face and repeat at 3–5x.
3. **Write the numbers down and compare with the last round,** including after animation-only changes. Our fit lost most of its gain while everyone was looking at the dance.
4. **Then leave the rest pose.** Check head up, down and turned, arms raised and a crouch, in close-up. Neck joins, profile mouths, hair through armpits and coats wrapping legs only appear there.
5. **Show the reviewer the overlay.** A non-expert can point at a red line that misses; "is the jaw right?" is much harder to answer.

## Shape and drawing choices that helped

| Area | What went wrong | What worked |
|---|---|---|
| Jaw and chin | Round primitives gave a ball-shaped chin | Head built from height rows of half-width, front and back depth read off the front and side panels, then smoothed |
| Nose and lips | Broad bumps ruined the front view | Relief in a narrow centre strip, so the profile changes and the front does not |
| Neck | Fixed cylinder broke when the head moved | Lower end follows the shoulders, upper end starts inside the jaw, blended between |
| Eyes in motion | Correct calm eyes looked sleepy in the film | Treat the sheet's eye as the calm pose; arch the upper lid for energy and lower the inner corners for anger |
| Hair ink | Many short, thick inner lines read as scratches | Heavy continuous outline, few long thin inner lines, nearly one flat colour |
| Long hair | Even strands looked like wires, so we merged them into one large sheet, which then read as a slab | Not solved in these nine revisions. Do not copy the sheet; use separate, layered locks with thickness, tapered tips and buried roots |
| Knees | Single joint looked folded | A short arc through the knee |
| Cloth and hair in dance | Passed in front of the body and tangled | Keep hair below the shoulders and coat below the waist behind the body plane |

Still unsolved: [a fringe that shows the brow in profile](../../../../researches/Q3/e6/README.md), [painted vs. fixed eyes](../../../../researches/Q2/e7/README.md), and [a small pose set for acceptance](../../../../researches/Q4/e1/README.md).
