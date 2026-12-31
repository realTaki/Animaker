# Ears: from one side and one front picture to a head with real ears

Use this for a human-like anime ear on a selected single-primitive GLB head before skinning and morph targets, closed or with neck, eye and mouth openings. Supported geometry and texture attributes matter; choose a suitable input and read about fifty source points. Check the selected head and any other node sharing its mesh on ordinary reload. Evidence: [Q2/e14](../../../../researches/Q2/e14/experiment.ipynb). Labels: **[measured]** in that study, **[seen]** on its three characters without a comparison, **[experience]** not proven.

**No head yet?** With a film of the bald head turning once, make it with [Head from a film](head-from-film.md) first. Its `head.glb` goes into the tool below as it is. For the two pictures save the front and the side frame that you chose there. The film guide already asks for the cheek line, so such a head should not be too wide beside the ears; check 5 below still tests it.

## What a script does and what an eye does

| Step | Who | With what |
|---|---|---|
| Read pixel places from a picture | eye | [`ruler_crop.py`](../../../../base/preview/ruler_crop.py) enlarges a part and draws numbered lines |
| Four landmarks and three loops in the side picture | eye | marks file, below |
| Two landmarks and the cheek line in the front picture | eye | marks file |
| How far the ear stands out in front | script on a plain background, else eye | `ears` in the marks file |
| Are the marks plausible? | script, then eye | `--check` prints a list and writes one picture |
| Head too wide beside the ear | script | head from a film: correct the [cheek line and the `ear` rows](head-from-film.md#3-the-numbers-read-by-eye) and build again; own fit: `drawn_line` of [`outline_surface.py`](../../../../base/fit/outline_surface.py) |
| Shape, seam, removal of the painted ears, paint, file | script | [`ears_from_pictures.py`](../../../../base/fit/ears_from_pictures.py) |
| Back of the ear | nobody sees it | `style`: a guess with defaults |

## Steps

```bash
python -m pip install -r base/qa/requirements.txt
python base/preview/ruler_crop.py side.png look.png                     # whole head: landmarks
python base/preview/ruler_crop.py side.png look.png 220 255 300 375     # the ear, enlarged: loops
python base/fit/ears_from_pictures.py marks.json head.glb --check check.png
python base/fit/ears_from_pictures.py marks.json head.glb --check check.png --output head-with-ears.glb
```

A complete marks file for each of three characters is in [examples.json](../../../../researches/Q2/e14/examples.json). `python researches/Q2/e14/tracing.py --output out.json --files DIR` writes them out next to their pictures and heads, ready to try. The help text of the tool lists every key.

**Pictures.** One exact side view and one exact front view of the same head, hair off, level camera. The face in the side picture may point left or right. If the two sides differ, take the one whose ear is drawn clearly; the other ear becomes its mirror image.

## Where to put the points

All points are `[column, row]` of the picture. Put them on the middle of the drawn line.

![Marks on Willow: side picture, side close, front picture, front close](ears-marks.jpg)

**Side picture, landmarks (purple).** `crown`: highest point of the skull. `chin`: lowest point of the chin, not of the neck. `nose`: tip. `back`: rearmost point of the skull. Nose and back give the size of the model in the picture, crown its height, so take one pixel care here.

**Side picture, loops.** Go around in one direction and end next to the start.

| Loop | What it follows | Points |
|---|---|---|
| `outer` (red) | The outer edge of the ear over the top, down the back, around the lobe. The front edge is hardly ever drawn: close it with three or four points on a nearly straight line from the front end of the top line to the front end of the lobe line. | 14 to 22, at least 12 |
| `hollow` (blue) | The inner edge of the rolled rim: the drawn line inside the outer edge, down to the top of the lobe, and back up along the front. The lobe stays outside. | 11 to 17, at least 10 |
| `bowl` (green) | The deep part beside the ear canal, often shaded: the lower part of the hollow. | about 10, at least 8 |

Put more points where the line bends. If the drawing has no inner lines, place `hollow` about an eighth of the ear height inside `outer` and `bowl` over the lower middle. **[experience]**

**Front picture.** `crown` and `chin` give the middle line and set a leaning head upright. Do not take the highest pixel of a leaning head as crown. Take the middle between left and right outline once above the ears and once at the ears, and draw the line through both. `cheek` is the face line in front of one ear, 7 to 9 points from a little above the ear, where the skull is still visible, along the line where ear and face meet, to a little below the lobe. `ears` is only needed when hair or a busy background hides the edge: the outer edge of each ear from top to lobe, about 8 points each.

## Check before building

The tool prints `ok` or `LOOK` for each point below and ends with an error code when something is wrong. Then look at `check.png` yourself:

1. Red, blue and green lie on their lines and nest: blue inside red, green inside blue.
2. The grey dots, the outline of the model, follow the drawn head above the ears and at nose and back. If not, crown, chin, nose or back is off.
3. The purple line in the front picture runs between the eyes and through the middle of the mouth.
4. The red line in front follows the outer edge of both ears, without hair, shadow or neck.
5. The grey dots beside the ear lie on the blue cheek line. If they lie outside, the head is too wide there. Fit it again, then come back.

After building, orange dots show the new outline in front. Turn the result with [`glb_tiles.py`](../../../../base/preview/glb_tiles.py) in clay and in colour at 0, 45, 90, 135, 180 and 270°.

**The head is too wide beside the ear.** Outlines cannot see the head behind an ear; it came out 6 to 8% too wide on three characters **[measured]**. If the head comes from `film_head.py`, correct `cheek.R`, `cheek.L` and the `ear` rows in its notes and build it again; [Q2/e17](../../../../researches/Q2/e17/experiment.ipynb) measures what these numbers do. In a fit of your own, give the fit the cheek line as one more front picture, about three times, so that it counts among many pictures:

```python
line = drawn_line([(half_width, height_below_crown), ...])   # same units as the outlines of the fit
r, *_ = fit(s, r, [*views, *[(0, 0)] * 3], [*outlines, *[line] * 3], skip=ears, ...)
```

For a head that was modelled by hand, narrow the rows beside the ear until the grey dots meet the line.

## How exact it has to be

On two heads with known ears, error in percent of the ear height, first true ear to model, then model ear to true head **[measured]**:

| Marks | Head 1 | Head 2 |
|---|---|---|
| as traced (18 and 20 points on the outer loop) | 2.8 / 3.8 | 3.3 / 2.4 |
| 12 points | 2.8 / 3.8 | 3.3 / 2.5 |
| 6 points | 3.5 / 4.4 | 3.6 / 2.9 |
| every point off by about 2% of the ear height | 2.8 / 3.7 | 3.3 / 2.4 |
| ear 5% too far back | 4.4 / 4.5 | 4.1 / 3.0 |
| stands out 25% less than drawn | 5.6 / 4.9 | 4.5 / 3.0 |

So twelve points are enough and an unsteady hand costs little. Spend the care on the **place** of the ear and on **how far it stands out**.

## Common mistakes

- **Leaving the painted ear on the head.** Two ears show from an angle. The tool removes the drawing on both sides and searches the second one, because AI pictures seldom put both ears at the same place **[seen]**. Set `painted_ears` to `false` if the texture has none.
- **Tracing the shadow under the lobe or the jaw line as part of the ear.** The outer loop ends where the lobe meets the cheek **[experience]**.
- **Lobe inside `hollow`.** The lobe then becomes a hole **[experience]**.
- **Points that shake by 4% of the ear height or more.** One of twelve tries gave folds **[measured]**. The tool reports folds and crossings after building: smooth the loop there, or take fewer points.
- **An ear flat against the head.** Usually the head is too wide (check 5), or the front picture is not straight **[seen]**.
- **Judging only from the side.** The side view shows neither the swing nor the back. A flat plate with the right outline scores almost as well as a full ear **[measured]**; rim and bowl matter for the look up close.

## What stays a guess

No level picture shows the back of the ear. `style` sets it, as parts of the ear height: `thickness` .07, `root_width` .65 (part of the width that is attached), `root_height` .8, `roll` .04, `hollow` .03, `bowl` .13. A narrow root (.5) was worse on both known heads, a wide one (.8) slightly better in three of four distances **[measured]**. If you have a picture from behind at 135°, compare the visible width of the back there and change `root_width` first **[experience]**. On two of three characters the ear shows earlier from behind than in the film, and the cause is not known **[measured]**.

Not covered: pointed and animal ears, ears under hair, a separate inner fold. For how an oblique picture can help to place an ear, see [Q2/e11](../../../../researches/Q2/e11/experiment.ipynb).

**Preserve relief at the final budget.** Fit the pinna rim, antihelix/concha and attachment as distinct shape constraints; use a dense intermediate only if its relief survives remeshing. [Q9/e15](../../../../researches/Q9/e15/experiment.ipynb) uses a genuine Sick ear, actual visible geometric normals and fixed96-point boundary. Dense source p95 .0501mm beats direct low .3184mm; the same198T transferred low and feature-track low reach .3241/.3633mm and reject. Compare actual folds, local normals, seams and source geometry at the deliverable density; high geometric curvature alone is not reliable anatomical edge identity.
