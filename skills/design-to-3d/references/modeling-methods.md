# Modeling methods for beginners

What to build each part from, in which order, and what usually goes wrong. Each statement carries one label:

- **[measured]** has a number in this repository.
- **[seen]** happened in one agent-built character, without a controlled test.
- **[general]** is common 3D character practice that we have not tested here.

![Examples of the helpers](modeling-methods.png)

The picture comes from `python tools/qa/draw-modeling-methods.py OUT.png`; `npm run check:modeling-methods` tests the helpers.

## Which drawing to believe

When panels disagree, choose one owner per question and ignore the others for it. **[general]**

| Question | Believe |
|---|---|
| Widths, left or right side, eye spacing | Front |
| Depth of forehead, nose, chin and skull | Side |
| How square the head is, cheek line | 45° view |
| Back hair, coat back | Back |
| Pose and expression | Film or key art, never the sheet |

If one-sided items disagree, the front view decides. Never bend the model differently per view.

## Head

- Describe it with rows of three numbers (half width, front, back) and let [`rows_from_views`](../../../base/fit/section_rows.py) read them from the front and side outlines. This was about twice as close as an agent's hand tuning on those views, but no better at an unseen angle. **[measured, [Q7/e2](../../../researches/Q7/e2/experiment.ipynb)]**
- Skip the ears, keep the nose as a narrow ridge, and set the squareness from one 45° outline. On three closed heads this beat both an ellipse and a fixed guess, clearly on one and slightly on two sample characters, where about 0.8% of height remained. **It fails on open face shells**, which is how game faces are often built: two Genshin faces were off by 2 to 3% at untouched angles. Model a closed skull first. **[measured, Q7/e2]**
- These rows give a base form. Cut eye and mouth openings afterwards, following [topology and deformation](topology-and-deformation.md).

## Eyes, mouth and ears

- Set the eye back into a shallow socket. The upper lid should overhang the iris and cast a soft shade on it. **[general]**
- Keep eye white, iris, pupil, highlight and lashes as separate layers, so each can be moved or hidden. **[general]**
- Close the eye mostly with the upper lid, along a curve over the eyeball. A lid moved in a straight line cuts through the eye halfway. Check the half-closed pose. **[general]**
- Put two or three closed edge loops around the mouth and each eye. Without them corners tear or crease when they open. **[general]**
- Place the ear from the side view: usually between brow and nose base, just behind the middle of the head, tilted slightly back. Many drawings differ, so measure first. **[general]**
- Starting points here: `base/model/orbital.ts`, `fixed-eye.ts` and `auricle.ts`.

## Hair

- Follow the [piece-first hair guide](topology-and-deformation.md#hair-and-layered-strips): broad separate pieces, each with thickness, one tapered tip and a root buried in the scalp or liner. A dozen to twenty is a common start, not a target; the drawing and the checks decide the count. **[general]**
- Do not make long hair from one large sheet. We did, over 26 guide chains, and a reviewer rejected it. The comparison is planned as [Q3/e8](../../../researches/Q3/e8/README.md). **[seen]**
- [`layoutLocks`](../../../base/neutral-study/hair-layout.mjs) places the first draft, and [`taperedLockData`](../../../base/neutral-study/tapered-lock.md) makes each solid. **It is for blocking out, not a hairstyle and not a default.** Its 22-lock sample exports as clean closed solids and hides the back of the scalp from six cameras, but 77 of its 231 lock pairs cut through each other. **[measured]** Replace the curves with ones traced from the drawing, vary widths and lengths, separate the crossing pairs with the [crossing gate](../../../base/qa/triangle-crossings.md), and compare at angles you did not model from.
- Shift outer locks half a step so they cover the gaps below. Mix wide, middle and thin locks; equal widths look like a comb. **[general]**

## Body, joints and hands

- Changing a finished base body is usually faster for a beginner than starting from nothing. Keep its edge layout, change proportions with named numbers, and check its licence before publishing. **[general]**
- Give every elbow, knee and finger joint at least three edge loops, better five, with one on the joint. **[general]**
- Plain skinning thins a joint: 71% of its depth is left halfway through a 90° bend, 38% at 135°. [`bendCorrection`](../../../base/rig/bend-correction.mjs) returns the corrective shape that brings it back to 100% on a test tube. **[measured; real joints are planned as [Q9/e2](../../../researches/Q9/e2/README.md)]** It does not add muscle bulge or stop skin crossing inside a tight bend.
- Spread a wrist twist over one or two extra forearm bones instead of one joint. **[general]**

## Clothes

- Draw the two border lines of a panel and fill the space with [`edgeSheet`](../../../base/garments/edge-sheet.mjs). It adds folds that grow towards the hem, gives the cloth thickness, and pushes it off simple body shapes. **[measured on one sample: closed, 6 mm clearance; a real garment is planned as [Q9/e3](../../../researches/Q9/e3/README.md)]**
- Start tight clothes as a copy of the body surface moved outwards. Then hide or delete the skin that can never be seen, so it cannot poke through. **[general]**
- Clearance in the rest pose proves nothing about motion. Check a crouch, raised arms and a turn. **[seen]**

## Cartoon shading and ink

- A two-tone shader turns small bumps into stains. [`softNormals`](../../../base/drawing/soft-normals.mjs) lights the face as if it were a smooth egg and leaves the shape alone. On a bumpy test face the worst case fell from four light and shadow patches to two. **[measured; real faces are planned as [Q10/e2](../../../researches/Q10/e2/README.md)]** Keep the real normals on ears and neck.
- For full control, bake a face shadow map: the light angles at which each point turns bright and dark. `shadowIntervals` makes a first version to paint over. Points facing forward need only the second number. **[general]**
- Outlines made from an enlarged copy tear at hard edges and colour seams. [`outlineShell`](../../../base/drawing/outline-shell.mjs) moves all copies of a corner together, even when they ask for different widths, so the gap is zero. **[measured on sample shapes; whole heads are planned as [Q10/e3](../../../researches/Q10/e3/README.md)]**
- Draw the outer line thicker than inner lines, thin it towards lock tips, and tie its width to screen size with limits. **[general]**

## Check the exported file

Check the file you hand over, not only the numbers in memory. [`mesh_report.py`](../../../base/qa/mesh_report.py) reads a GLB back and counts holes, zero-size triangles, folds, wrongly turned faces and self crossings, with node and rest-pose transforms applied: `python base/qa/mesh_report.py MODEL.glb --check`. Open sheets such as an eye lid fail `--check` on purpose; read the counts instead.

## Order of work

1. Settle contradictions between drawings, and proportions in head heights.
2. Bare head from rows, checked at front, side and 45°.
3. Body and joints, checked in a bend.
4. Eyes, mouth and ears.
5. Hair in layers, then clothes.
6. Shading and ink last, since they can hide a wrong shape.
7. After every step, overlay the drawing in red and compare the number with the last round.
