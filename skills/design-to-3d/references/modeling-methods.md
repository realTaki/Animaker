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

- Describe it with rows of three numbers (half width, front, back) and let [`rows_from_views`](../../../base/fit/section_rows.py) read them from the front and side outlines. This was two to three times closer than an agent's hand tuning on those views, but not at an unseen angle. **[measured, [Q7/e2](../../../researches/Q7/e2/README.md)]**
- Skip the ears, keep the nose as a narrow ridge, and set the squareness from one 45° outline. **[measured, Q7/e2]**
- These rows give a base form. Cut eye and mouth openings afterwards, following [topology and deformation](topology-and-deformation.md).

## Eyes, mouth and ears

- Set the eye back into a shallow socket. The upper lid should overhang the iris and cast a soft shade on it. **[general]**
- Keep eye white, iris, pupil, highlight and lashes as separate layers, so each can be moved or hidden. **[general]**
- Close the eye mostly with the upper lid, along a curve over the eyeball. A lid moved in a straight line cuts through the eye halfway. Check the half-closed pose. **[general]**
- Put two or three closed edge loops around the mouth and each eye. Without them corners tear or crease when they open. **[general]**
- Place the ear from the side view: usually between brow and nose base, just behind the middle of the head, tilted slightly back. Many drawings differ, so measure first. **[general]**
- Starting points here: `base/model/orbital.ts`, `fixed-eye.ts` and `auricle.ts`.

## Hair

- Follow the [piece-first hair guide](topology-and-deformation.md#hair-and-layered-strips): roughly a dozen to twenty broad pieces, each with thickness, one tapered tip and a root buried in the scalp or liner. **[general]**
- Do not make long hair from one large sheet. We did, over 26 guide chains, and a reviewer rejected it. The comparison is planned as [Q3/e7](../../../researches/Q3/e7/README.md). **[seen]**
- [`layoutLocks`](../../../base/neutral-study/hair-layout.mjs) places the first draft, and [`taperedLockData`](../../../base/neutral-study/tapered-lock.md) makes each solid. The sample's 22 locks cover the back of the scalp. **[measured]** It only spaces roots evenly, so use it for blocking out: replace its curves with ones traced from the drawing, vary widths and lengths, then run the [crossing gate](../../../base/qa/triangle-crossings.md), because neighbouring locks can touch.
- Shift outer locks half a step so they cover the gaps below. Mix wide, middle and thin locks; equal widths look like a comb. **[general]**

## Body, joints and hands

- Changing a finished base body is usually faster for a beginner than starting from nothing. Keep its edge layout, change proportions with named numbers, and check its licence before publishing. **[general]**
- Give every elbow, knee and finger joint at least three edge loops, better five, with one on the joint. **[general]**
- Plain skinning thins a joint: 71% of its depth is left halfway through a 90° bend, 38% at 135°. [`bendCorrection`](../../../base/rig/bend-correction.mjs) returns the corrective shape that brings it back to 100% on a test tube. **[measured]** It does not add muscle bulge or stop skin crossing inside a tight bend.
- Spread a wrist twist over one or two extra forearm bones instead of one joint. **[general]**

## Clothes

- Draw the two border lines of a panel and fill the space with [`edgeSheet`](../../../base/garments/edge-sheet.mjs). It adds folds that grow towards the hem, gives the cloth thickness, and pushes it off simple body shapes. **[measured on one sample: closed, 6 mm clearance]**
- Start tight clothes as a copy of the body surface moved outwards. Then hide or delete the skin that can never be seen, so it cannot poke through. **[general]**
- Clearance in the rest pose proves nothing about motion. Check a crouch, raised arms and a turn. **[seen]**

## Cartoon shading and ink

- A two-tone shader turns small bumps into stains. [`softNormals`](../../../base/drawing/soft-normals.mjs) lights the face as if it were a smooth egg and leaves the shape alone. On a bumpy test face the worst case fell from four light and shadow patches to two. **[measured]** Keep the real normals on ears and neck.
- For full control, bake a face shadow map: one number per point for the light angle at which it turns dark. `shadowThresholds` makes a first version to paint over. **[general]**
- Outlines made from an enlarged copy tear at hard edges and colour seams. [`outlineShell`](../../../base/drawing/outline-shell.mjs) moves all copies of a corner together, so the gap is zero. **[measured]**
- Draw the outer line thicker than inner lines, thin it towards lock tips, and tie its width to screen size with limits. **[general]**

## Order of work

1. Settle contradictions between drawings, and proportions in head heights.
2. Bare head from rows, checked at front, side and 45°.
3. Body and joints, checked in a bend.
4. Eyes, mouth and ears.
5. Hair in layers, then clothes.
6. Shading and ink last, since they can hide a wrong shape.
7. After every step, overlay the drawing in red and compare the number with the last round.
