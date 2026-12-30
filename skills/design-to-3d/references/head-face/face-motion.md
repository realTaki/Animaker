# A first blink and an opening mouth

Use this when you have a `head.glb` from [Head from a film](head-from-film.md), with or without [ears](ears.md), and want to know whether it can move before you spend time on hair, teeth or a rig. One command adds three shape keys, `blink.R` (the eye on the left of the picture), `blink.L` and `mouth.open`:

```bash
python base/fit/face_motion.py head.glb moving.glb --clip --picture look.png
```

The head at rest stays exactly as it was. `--clip` adds a short animation, so any GLB viewer shows the motion. `--picture` needs Node with this repository's packages and Chrome or Chromium. The head must still have the openings that `film_head.py` made.

**[measured]** marks what [Q4/e13](../../../../researches/Q4/e13/experiment.ipynb) supports, **[experience]** what worked for us and was not compared.

## What a script does and what an eye does

| Step | Who | With what |
|---|---|---|
| Find the openings, move lids, jaw, lips and the pocket behind them | script | `face_motion.py` |
| Look for new crossings and folds in 20 steps of blink, mouth and both together | script | the same command; it prints `ok` or `LOOK` and ends with an error for `LOOK` |
| How much room there is between lash and brow | eye | `--lid`, below |
| Does it look like the character? Is the chin smooth? | eye | `look.png`, below |

## How the points move

These are the ideas to keep if you build the motion by hand in Blender or for another mesh.

1. **Close the upper lid onto the lower one.** The lids meet low, in a flat bow at about the height of the lower lid, and the outer corners come down a little. The [drawn Pilot reference](../../../../researches/Q4/e2/inputs/eye-reference.png) does the same. **[experience]**
2. **Let the lids slide over the face.** A shape key moves each point along a straight line. The face is round there, so a lid that goes straight down cuts into the eye on the way, even if it looks right when closed. Follow the surface, and let the closed lid stand out a little more so that the half-closed one is still in front. Straight lids cut into eye or skin on four of five heads, on one from a tenth of the way. **[measured]**
3. **Keep the lash in one piece.** The lash is painted on the skin. A strip above the lid moves as a whole, the skin above it stretches, and the brow stands still. The skin beside the corners comes along, or the lash tips stay behind. **[experience]**
4. **Push squeezed triangles apart.** At the corners of the eyes and below a small mouth, triangles turn over although every point has a sensible target. The tool moves only those points sideways until each triangle keeps a share of its size. Without this step all five heads had new folds or crossings; with it none had. **[measured]**
5. **Turn the jaw, move the lip.** The chin turns around a hinge near the ears and goes down about 2.5% of the head height. The lower lip goes further. The neck stands still. **[experience]** A jaw pulled straight down was just as free of crossings, so this is for the look.
6. **Open a very small mouth sideways too.** A mouth drawn as a short dash otherwise opens into a slit. **[experience]**

## What to look at, and what to change

All amounts are shares of the height from crown to chin: .01 is 5 pixels on a head that is 500 pixels high.

| What you see | Change |
|---|---|
| The brow moves with the lid | Lower `--lid` (.075). In the front picture measure from the upper edge of the lash to the lower edge of the brow, and stay below that. Pilot's brow is close to the eye and needed .035 |
| The lash is stretched into a wide dark band | The strip that keeps its shape is thinner than the drawn lash. Raise `--lash` (.022) to the thickness of the lash, and lower `--lid` by as much if the brow then moves |
| The eyes close too low or too high | `--meet`: 0 on the lower lid, 1 on the upper (.12) |
| The mouth opens too little | `--room`: how far the lower lip may go towards the chin (.5), and `--mouth`, its way at most (.075) |
| A spur or a dent on the chin, seen **from the side** | `--room` is too large |
| `LOOK` for the blink | First the eye line of the head: a corner that is too pointed or doubles back. Trace it again in the notes and rebuild |

**Look at the plain shape exactly from the side with the mouth wide open.** One of our heads grew a spur on the chin while every count of crossings and folds was zero, and from the front nothing was visible. We repaired the tool, but with `--room .8` the spur returns. Up to .65 all five heads passed the counts. **[measured]**

## What it does not do

- The crease above the eye and the edge of the lash fray when the eye closes, because both are painted on skin that stretches, on a mesh of about 12,000 triangles. The drawn reference has clean lines there. It is good enough to judge the motion and for a small figure. For close-ups make lash and crease separate pieces that ride on the lid, and check them as in [Eyes and expression](eyes-and-expression.md).
- The mouth shows a plain dark pocket. Teeth and tongue are separate parts. Pilot's [drawn wide mouth](../../../../researches/Q4/e3/inputs/mouth-reference.png) is about half again as high as the one from the standard amounts.
- One closed and one open shape: no smiling eyes, no vowels, no brows, no rig.
- The mesh is a regular grid with loops around the openings, not a hand-made face topology.
- The tool was adjusted until these five heads passed, so a sixth can still show something new. The printed checks are there for that.
- Four heads with ears from [`ears_from_pictures.py`](../../../../base/fit/ears_from_pictures.py) also passed. That was a try outside the experiment. **[experience]**
