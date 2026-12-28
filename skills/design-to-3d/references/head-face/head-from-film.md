# A painted head from one turntable film

Use this when you have a film of a bald head that turns once, and want a head with neck, eye openings and mouth in a standard GLB. A script does everything that can be calculated. This page describes the few numbers that somebody has to read off the pictures by eye.

```bash
python base/fit/film_head.py look  notes.json out/    # pictures with rulers, to read the numbers from
python base/fit/film_head.py check notes.json out/    # your numbers drawn on the film, with warnings
python base/fit/film_head.py build notes.json out/    # head.glb, report.json, result.png; one to two minutes
```

It needs `numpy`, `scipy`, `opencv-python` and `Pillow`, and for the result pictures Node with this repository's packages and Chrome or Chromium. The format of `notes.json` is at the top of [`film_head.py`](../../../../base/fit/film_head.py). [Five finished pages of notes](../../../../researches/Q2/e17/notes/) are there to copy from.

**[measured]** marks what an experiment supports, **[experience]** what worked for us and was not compared.

## 1. The film

- One bald head with neck, upright, on a plain background that differs from the skin. The figure turns, the camera stands still. A full turn is best, because it corrects its own angles. **[experience]**
- The ears, eyes and brows must be drawn: the angles are found by following such marks, and a bare back of the head gives none. **[measured, [Q1/e5](../../../../researches/Q1/e5/experiment.ipynb)]**
- An uneven speed does no harm. A jump does, unless you name it (step 3). **[measured, Q1/e5]**
- No hair, hat, shoulder or hand may touch the outline between crown and neck. If the film shows something beside the figure, such as a caption, give `box`. **[experience]**

## 2. Look

Write a first `notes.json` with only `film` and `turn` (first and last frame, `0` and `360`), then run `look`. You get `frames.png`, 48 numbered frames to choose from. Two more groups of pictures appear as the notes grow, so run `look` three times:

- `front.png` and `side.png`, once the notes name these two frames: the frames enlarged, with rulers in film pixels;
- `eye.R.png`, `eye.L.png` and `mouth.png`, once the notes also hold the chin: the details enlarged further.

Always read numbers from the rulers and never from the size of the enlarged picture. An agent that views pictures scaled down makes this mistake easily.

## 3. The numbers read by eye

Each step names the picture to look at. "%" means percent of the height from crown to chin, about 5 pixels in a film whose head is 500 pixels high.

**Turn: `frames.png`.** One entry for the first and one for the last frame, with the rough angle. The angle grows when the face first turns to the *left* of the picture; for the other direction write `-360`. Compare neighbouring pictures: where the head suddenly looks the other way, the film has a jump. Then add the last frame before and the first frame after it, with rough angles: Manju's film has `[72, -80], [74, 72]`. *Common mistake:* the wrong direction. It spoils the whole head, and `check` tells you.

**Front frame: `frames.png`.** The frame with the same amount of both ears and cheeks. The eyes are cut and painted as if it were exactly 0°, so this choice moves them. `build` reports the angle it found for this frame. If it is more than 3° off, take a neighbouring frame and trace again.

**Side frame: `frames.png`.** The frame where the nose stands out furthest and only one eye is visible. A few degrees do not matter.

**`chin`: `front.png`.** The lowest point of the *face* outline, in the middle. In painted films this is the lower edge of the dark line. In shaded films without a line the shaded underside still belongs to the face. *Common mistake:* the shadow on the neck taken for the chin.

**`ear`, top and bottom, in both frames: `front.png` and `side.png`.** The highest and the lowest row that any part of either ear reaches, lobe and earring included. **This is the number to be careful with.** In these rows the outline shows the ear and not the head, so the tool ignores it there. A lobe left outside the range is taken for a cheek. If in doubt, go 2 to 3% further on both sides. *How to check:* in `check.png` no part of an ear may stick out below the blue line. *Common mistake:* a hanging lobe taken for the jaw, as happened to us with Manju. No warning finds it.

**`nose`, top and bottom: `side.png`.** From the dip between the eyes down to just below the lower lip, although the name says nose. Inside this range the profile is kept sharp, and outside it is smoothed.

**`throat` and `nape`: `side.png`, then compare `front.png`.** The last rows, at the front and at the back of the neck, before the neck widens into the shoulder or a collar begins in *either* picture. If in doubt, stay above. `cut` is where the model ends, a little below both.

**`eye.R` and `eye.L`: `eye.R.png` and `eye.L.png`.** `eye.R` is the eye on the left of the picture. Trace the *opening*, meaning everything that will be a hole in the skin:

1. Start at the outer corner, where the white ends.
2. Go along the *lower* edge of the upper lash. The lash stays on the skin, and the lash tips are outside.
3. Go around the inner corner along the edge of the white.
4. Come back along the lower edge of the iris and of the white. A thin lower line stays on the skin.

Set 14 to 20 points, closer together at the corners. *How to check:* in `check.png` the green line runs through the points, no white is outside it, and no skin or lash is inside. *Common mistakes:* tracing the outside of the lash, which makes the eye too tall; cutting the corners with too few points; tracing one eye and mirroring it when the head is not exactly at the front.

**`mouth`: `mouth.png`.** Three to five points along the drawn line, from the left end to the right end. Rough is enough, because the tool moves the points onto the ink. The ends are taken as you set them.

**`lean`, only if needed: `front.png`.** Compare the line through both eyes with the grid. If the head leans in the front frame but not in the others, give the angle in degrees; `check` proposes it. If it leans in all frames, leave it alone. **[experience]**

## 4. Check, before building

Run `check`, read the warnings, and then look at `check.png` yourself. An empty list of warnings is no proof, as the table shows.

## 5. How exact each number must be

We made each number wrong on purpose, on two sample heads whose true shape is known, and the ear rows and traced lines on all five heads. **[measured, [Q2/e17](../../../../researches/Q2/e17/experiment.ipynb)]**

| Number | Error we made | What happened | Does `check` warn? |
|---|---|---|---|
| Direction of `turn` | reversed | Useless head: 3 and 11% off instead of about .5% | yes |
| Last angle of `turn` | 330° instead of 360° | Nothing, a full turn corrects itself | no |
| `ear` ends too early | 3% | Head 2 to 5% wider at each side on four of five heads | **no** |
| | 6% | 3 to 7% wider on all five | **no** |
| `ear` starts too late | 6% | 1 to 6% wider on four of five | **no** |
| `ear` range too long | 3% at both ends | Up to 1% wider | no |
| `chin` | 2% | Hardly anything | on one of two |
| | 4% | Hardly anything, but one of the two could not be built when the row was too high | yes |
| `throat`, `nape`, `cut` | 2% too high to 8% too low | Hardly anything, as long as no collar or shoulder starts there | if there is a step |
| `nose` range | 5% at both ends | Hardly anything | hardly ever |
| Front frame | 4 frames late | Shape the same, but the face is painted and cut 4° off | `build` reports it |
| `mouth` | up to 1.5% too high or low | Moved back onto the ink, within .4% | no |
| | 3% | Stays wrong, because no ink is within reach | often |
| Eye line | every second of 13 to 20 points | Up to .2 to 1.1% off | no |
| | 4 or 5 points | Up to .7 to 2.5% off | yes |

So the outline of the film carries the shape, and most rows only say where to look. Spend your time on three things: the ear rows, a front frame at 0°, and the eye lines, because an eye that is traced wrongly is cut wrongly.

## 6. Build and judge the result

`report.json` should show no crossings, folds or wrongly turned edges, and exactly 96 open edges, which are the rims of the two eye openings and the mouth. On the five films the outline error on frames that were not used was .17 to .27% of the height. Two films whose frames wobbled by about .4% still gave .36 and .39%. **[measured, Q2/e17]** We would look for a mistake above .5%: a jump without an entry, or something else in the outline.

Then look at `result.png`, whose first row is the film and whose other rows are the model:

| What you see | Where to look |
|---|---|
| Cheeks or jaw wider than in the film | `ear` ends too early |
| Eyes stand in a different place at 45° than in the film | front frame not at 0° |
| Skin or lash inside the eye, or white on the skin | the eye line |
| Neck bulges, or a dark or white band at its end | `throat`, `nape`, `cut` too low |
| Whole head squeezed or out of shape | direction in `turn`, or a jump without an entry |
| Nose or lips worn flat | `nose` range too short |

The outline score hardly shows folds under the jaw or a wrong eye. Look from below and from behind too. **[measured, [Q2/e15](../../../../researches/Q2/e15/experiment.ipynb), [Q2/e16](../../../../researches/Q2/e16/experiment.ipynb)]**

## What it does not do

- No ears: the skin is closed there and shows the painted ear. How wide the head is beside the ears is a guess from the rows above and below, and tends to come out too wide.
- No hair, teeth or tongue, and no moving lids. The mesh is a regular grid of about 12,000 triangles, a base to work on and not a finished topology.
- Known flaws: streaks at the far eye corner beyond about 40°, a hook-shaped shade at the cut of the neck, and a jaw line softer than drawn.

## Where each step was tested

| Step | Script | Experiment |
|---|---|---|
| Angle of every frame | [`turntable_angles.py`](../../../../base/fit/turntable_angles.py) | [Q1/e5](../../../../researches/Q1/e5/experiment.ipynb) |
| One smooth surface | [`outline_surface.py`](../../../../base/fit/outline_surface.py) | [Q7/e4](../../../../researches/Q7/e4/experiment.ipynb) |
| Chin and neck | [`head_neck.py`](../../../../base/fit/head_neck.py) | [Q2/e15](../../../../researches/Q2/e15/experiment.ipynb) |
| Paint | [`paint_views.py`](../../../../base/fit/paint_views.py) | [Q10/e4](../../../../researches/Q10/e4/experiment.ipynb) |
| Eye and mouth openings | [`face_openings.py`](../../../../base/fit/face_openings.py) | [Q2/e16](../../../../researches/Q2/e16/experiment.ipynb) |
| The whole recipe on new heads, and wrong numbers | [`film_head.py`](../../../../base/fit/film_head.py) | [Q2/e17](../../../../researches/Q2/e17/experiment.ipynb) |
