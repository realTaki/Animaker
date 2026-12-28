# A painted head from one turntable film

Use this when you have a film of a bald head that turns once, and want a head with neck, eye openings and mouth in a standard GLB. A script does everything that can be calculated. This page describes the few numbers that somebody has to read off the pictures by eye.

```bash
python base/fit/film_head.py look  notes.json out/    # pictures with rulers, to read the numbers from
python base/fit/film_head.py check notes.json out/    # your numbers drawn on the film, with warnings
python base/fit/film_head.py build notes.json out/    # head.glb, report.json, result.png; one to two minutes
```

The format of `notes.json` is at the top of `film_head.py`. It needs `numpy`, `scipy`, `opencv-python` and `Pillow`, and for the result pictures Node with this repository's packages. [Five finished pages of notes](../../../../researches/Q2/e17/notes/) are there to copy from.

**[measured]** marks what an experiment supports, **[experience]** what worked for us and was not compared.

## What a script does and what an eye does

The experiments in the last column link back to this page. A step without one is experience.

| Step | Who | With what | Tested in |
|---|---|---|---|
| Choose a film | eye | section 1 | experience; angles in [Q1/e5](../../../../researches/Q1/e5/experiment.ipynb) |
| Find jumps, enlarge the pictures, draw rulers | script | `look` | [Q2/e17](../../../../researches/Q2/e17/experiment.ipynb) |
| Read two frame numbers, some rows and the lines of eyes, mouth and cheeks | eye | section 3 | Q2/e17: how exact, and two readers who had only this page |
| Are the numbers plausible? | script, then eye | `check` | Q2/e17: which mistakes it finds |
| Angle of every frame | script | [`turntable_angles.py`](../../../../base/fit/turntable_angles.py) | Q1/e5 |
| One smooth surface | script | [`outline_surface.py`](../../../../base/fit/outline_surface.py) | [Q7/e4](../../../../researches/Q7/e4/experiment.ipynb) |
| Width beside the ears | script, from the traced cheek line | `drawn_line` in the same file | [Q2/e14](../../../../researches/Q2/e14/experiment.ipynb), Q2/e17 |
| Chin and neck | script | [`head_neck.py`](../../../../base/fit/head_neck.py) | [Q2/e15](../../../../researches/Q2/e15/experiment.ipynb) |
| Paint | script | [`paint_views.py`](../../../../base/fit/paint_views.py) | [Q10/e4](../../../../researches/Q10/e4/experiment.ipynb) |
| Eye and mouth openings | script, along the traced lines | [`face_openings.py`](../../../../base/fit/face_openings.py) | [Q2/e16](../../../../researches/Q2/e16/experiment.ipynb) |
| Judge the result | script, then eye | `report.json`, `result.png`, section 6 | Q2/e15 and Q2/e16: what a score does not show |

## 1. The film

- One head without hair, upright, on a plain background that differs from the skin. The figure turns, the camera stands still. A full turn is best, because it corrects its own angles. Shoulders, clothes and a collar below the neck are fine. **[experience]**
- The ears, eyes and brows must be drawn: the angles are found by following such marks, and a bare back of the head gives none. **[measured, Q1/e5]**
- An uneven speed does no harm. A jump does, unless you name it (step 3). **[measured, Q1/e5]**
- Between crown and chin nothing but the ears may touch the outline: no hair, hat or hand. If the film shows something beside the figure, such as a caption, give `box`. **[experience]**

## 2. Look, three times

`look` makes more pictures as the notes grow. Start with only the film:

```json
{"film": "turn.mp4"}
```

1. You get `frames.png`, 48 numbered frames, and `jumps.png` if the film has a jump. The tool prints the last frame number and the jumps it found. Now add `turn`, and the front and side frame: `"front": {"frame": 0}, "side": {"frame": 80}`.
2. You get `front.png` and `side.png`, enlarged with rulers, and `near front.png` and `near side.png`, the frames right before and after. Correct the two frames, run `look` again if you changed them, and add the rows: `chin`, `ear`, `nose`, `throat`, `nape`, `cut`.
3. You get `eye.R.png`, `eye.L.png`, `mouth.png`, `cheek.R.png` and `cheek.L.png`. Trace the lines.

Always read numbers from the rulers and never from the size of the enlarged picture. An agent that views pictures scaled down makes this mistake easily; cut out and enlarge a part if the rulers are hard to read. Rows in `front` are rows of the front frame, rows in `side` are rows of the side frame. The head can sit a few pixels higher in one of them.

## 3. The numbers read by eye

Each step names the picture to look at. "%" means percent of the height from crown to chin, about 5 pixels in a film whose head is 500 pixels high.

**`turn`: `frames.png`, `jumps.png`.** Pairs of frame and rough angle, for the first and the last frame and on both sides of every jump. The angles are:

| The head shows | Angle |
|---|---|
| the face from the front | 0, and 360 after a full turn |
| a profile looking to the left of the picture | 90 |
| the back | 180 |
| a profile looking to the right | 270, or -90 |

- A film that starts at the front and first turns to the left: `[[0, 0], [last, 360]]`. First to the right: `[[0, 0], [last, -360]]`.
- `turn` also selects the part of the film. Frames before the first and after the last entry are ignored, so a film that goes on with hair or with the whole body is no problem: end `turn` where the bald turn ends.
- With a jump, follow the angle on each side of it and count on from there. Manju's film turns right to about -80, jumps to a left profile and goes on to the front: `[[0, 0], [72, -80], [74, 72], [236, 360]]`. The direction may change at a jump.
- If the film does not start exactly at the front, still write the rough angle you see.

*Common mistake:* the wrong direction. It spoils the whole head, and `check` tells you.

**Front frame: `near front.png`.** The frame with the same amount of both ears and cheeks. The eyes are cut and painted as if it were exactly 0°, so this choice moves them. It is hard to judge within a few degrees, above all when the head leans. `check` prints the angle it found, which can itself be off by a degree or two. Below 3° keep your frame; otherwise take the one it proposes and trace again.

**Side frame: `near side.png`.** The frame where the nose stands out furthest and only one eye is visible. A few degrees do not matter.

**`chin`: `front.png`.** The lowest point of the *face* outline, in the middle. In painted films this is the lower edge of the dark line. In shaded films without a line the shaded underside still belongs to the face. *Common mistake:* the shadow on the neck taken for the chin.

**`ear`, top and bottom, in both frames: `front.png` and `side.png`.** The highest and the lowest row that any part of either ear reaches, lobe and earring included. In these rows the outline shows the ear and not the head, so the tool ignores it there. A lobe left outside the range is taken for a cheek. Add 1 to 2% on both sides, and in doubt 3%: too long costs less than too short. A line that runs on from the lobe along the jaw is not ear. If the head leans, the two ears sit at different heights; the range covers both. *How to check:* in `check.png` no part of an ear may stick out below the blue line. *Common mistake:* a hanging lobe taken for the jaw, as happened to us with Manju. No warning finds it.

**`cheek.R` and `cheek.L`: `cheek.R.png` and `cheek.L.png`.** The line where the face ends and the ear begins. It is the only thing that says how wide the head is beside the ears, and the head follows it exactly. Start a little above the ear on the outline of the skull, follow the line in front of the ear, and end a little below the lobe on the outline of the jaw. Set 6 to 10 points on the outer half of the line, on the side of the ear. Where the skull line steps inwards along the top of the ear, cut across the step. One side is enough, for example when the line is not drawn on the other. *How to check:* in `check.png` the blue line meets the outline of the head above and below the ear. *Common mistake:* following the folds inside the ear.

**`nose`, top and bottom: `side.png`.** From the dip between the eyes down to just below the lower lip, although the name says nose. Inside this range the profile is kept sharp, and outside it is smoothed.

**`throat`, `nape` and `cut`: `side.png`, compare `front.png`.** The last rows of bare neck, `throat` below the chin and `nape` at the back, before the shoulder or a collar begins. With bare shoulders take the row where the neck starts to widen in the front picture, for both. `throat` must lie below the `chin` row, even if a collar starts right there in the front picture: the tool follows every outline down only until it steps outwards. If in doubt, stay above. `cut` is where the model ends, about 1 to 2% below the lower of the two.

**`eye.R` and `eye.L`: `eye.R.png` and `eye.L.png`.** `eye.R` is the eye on the left of the picture. Trace the *opening*, meaning everything that will be a hole in the skin, once around in either direction:

1. Start at the outer corner, where the white ends. A lash that runs down beside the white stays on the skin.
2. Go along the *lower* edge of the upper lash. The lash stays on the skin, and the lash tips are outside.
3. Go around the inner corner along the edge of the white.
4. Come back along the lower edge of the iris and of the white. A thin lower line stays on the skin.

Where the white fades into the skin without a line, continue the curve between the places where you can see it.

The hole is filled again: `head.glb` holds the eyes as separate parts just behind it, painted with the front frame. Set 14 to 20 points, closer together at the corners. *How to check:* in `check.png` the green line is what will be cut. It is smoothed, so it may miss a corner point by a pixel or three; if white stays outside, move that point outwards. No skin or lash should be inside. *Common mistakes:* tracing the outside of the lash, which makes the eye too tall; cutting the corners with too few points; tracing one eye and mirroring it when the head is not exactly at the front.

**`mouth`: `mouth.png`.** Three to five points along the drawn line, from the left end to the right end. Rough is enough, because the tool moves the points onto the ink. The ends are taken as you set them.

**`lean`, only if needed: `front.png` and `frames.png`.** Compare the line through both eyes with the grid, and then the height of the two ears from behind. If the front frame leans more than the back view, give the difference in degrees; `check` proposes a number from the eyes. If front and back lean alike, leave it alone. **[experience]**

## 4. Check, before building

`check` draws your numbers on the film, prints warnings and the angles of your two frames. Then look at `check.png` yourself. Use trusted front and side feature frames; when tracking cannot support them, choose a better frame or film. Paint uses nearby trusted side views (a 20° input guard, not a measured accuracy tolerance); a featureless rear may be explicitly marked approximate. A missing silhouette row or invalid trace needs fresh observations rather than an inferred measurement. An empty list of warnings is no proof, as the table shows.

## 5. How exact each number must be

In the archived Q2/e17 study, each number was made wrong on purpose, on new renders of two already-used sample identities whose true shape is known, and the ear rows and traced lines on all five. Later input/export guards were regression-tested separately; these original numbers were not remeasured. "Wider" is the change of the half width seen from the front, at the worst row. **[measured, Q2/e17]**

| Number | Error we made | What happened | Does `check` warn? |
|---|---|---|---|
| Direction of `turn` | reversed | Useless head: 3.7 and 10.6% off instead of about .5% | yes |
| Last angle of `turn` | 330° instead of 360° | Nothing, a full turn corrects itself | no need |
| Cheek line | missing | 1 to 5% wider beside the ears | yes |
| | 2% too far in or out | The head follows, 1 to 2% narrower or wider | **no** |
| `ear` ends too early | 3% | up to 1% wider | **no** |
| | 6% | 1 to 2.5% wider | **no** |
| `ear` starts too late | 6% | up to .7% wider | no |
| `ear` range too long | 3 to 6% at both ends | up to .7% | no |
| `chin` | 2% | Hardly anything | sometimes |
| | 4% | Hardly anything, but one head could not be built | yes |
| `throat`, `nape`, `cut` | 2% too high to 8% too low | Up to .7%, as long as no collar or shoulder starts there | if there is a step |
| `nose` range | 5% at both ends | Hardly anything | hardly ever |
| Front frame | 4 frames late | Shape the same, but the face is painted and cut 4° off | `check` prints the angle |
| `mouth` | up to 1.5% too high or low | Moved back onto the ink, within .4% | no need |
| | 3% | Stays wrong: no ink within reach | often |
| Eye line | half of 13 to 20 points | Up to .2 to 1.1% off | no |
| | 4 or 5 points | Up to .7 to 2.5% off | yes |

So the outline carries the shape, and most rows only say where to look. The cheek line also protects against wrong ear rows: before the tool had it, a range that ended 6% too early made the heads 3 to 7% wider. Spend your time on three things that are taken as you draw them: the cheek line, the front frame and the eye lines.

## 6. Build and judge the result

Use a fresh `report.json` with `export validation: PASS` to confirm that the actual GLB read-back has the four intended parts, their deliberate simple boundary cycles (head 24+36+36, each eye 36, mouth pocket 24), and no measured zero-area triangles, over-shared edges, wrong edge direction, severe folds or strict crossings. The structural gate is not an artistic acceptance test. An invalid export returns nonzero and records its faults; `NOT_BUILT` means any old file in the output folder was not validated by this run.

In the **archived** five-film Q2/e17 study, the registered row-outline residual on omitted trusted frames was .17 to .27% of height (controlled .4% image warp: .36 and .39%). It excludes ear rows and removes each view's median horizontal residual, using film-estimated cameras and interpolated corrections. It is not a fixed-camera or independent identity holdout, and cannot establish neck, paint, optical or exported surface accuracy. The one-way source-to-carrier comparison excludes the ear region and precedes eye/mouth cuts. Two sequential agent readers were formative, not matched validation of the last guide. View the actual geometry from several angles.

Then look at `result.png` (it needs Chrome or Chromium; without it open `head.glb` in any viewer), whose first row shows film frames near 0, 45, 90, 180 and 315° (the tool's own choice, not your front frame), and whose other rows show the model, painted, plain, and from below, above and behind:

| What you see | Where to look |
|---|---|
| Cheeks or jaw wider than in the film | no cheek line, or `ear` ends too early |
| A dark stroke or a piece of an ear on the cheek | the cheek line; without it the front picture is painted onto a head that is too wide |
| Eyes stand in a different place at 45° than in the film | front frame not at 0° |
| Eyes or mouth tilted | `lean` |
| Skin or lash inside the eye, or white on the skin | the eye line |
| Neck bulges, or a dark or white band at its end | `throat`, `nape`, `cut` too low |
| Whole head squeezed or out of shape | direction in `turn`, or a jump without an entry |
| Nose or lips worn flat | `nose` range too short |

The outline score hardly shows folds under the jaw or a wrong eye. Look from below and from behind too. **[measured, Q2/e15, Q2/e16]**

## What it does not do

- No ears: the skin is closed there and shows the painted ear. Ears that stand out are the [next step](ears.md). That tool takes this `head.glb` as it is, together with the front and the side frame saved as pictures. We ran both in a row on Pilot, Manju, Willow and one sample: no holes, folds or crossings. **[experience]**
- No hair, teeth or tongue, and no moving lids. The mesh is a regular grid of about 12,000 triangles, a base to work on and not a finished topology.
- No drawn outlines. They belong to the drawing style and are added when the head is rendered.
- Known flaws that no note can repair: at 45° the eyes sit about 1.5 to 2% of the height off their place in the film, with streaks at the far eye corner; the shade under the jaw can reach onto the chin and has an uneven edge; a hook-shaped shade at the cut of the neck; a mouth drawn with a gap becomes one line; the jaw line is softer than drawn.
