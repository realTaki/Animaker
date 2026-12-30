# Modeling methods for beginners

What to build each part from, in which order, and what usually goes wrong. Each statement carries one label:

- **[measured]** has a number in this repository.
- **[seen]** happened in one agent-built character, without a controlled test.
- **[general]** is common 3D character practice that we have not tested here.

![Examples of the helpers](modeling-methods.png)

The picture comes from `python tools/qa/draw-modeling-methods.py OUT.png`; `npm run check:modeling-methods` tests the helpers.

## Start with a lawful source if useful

**[general]** A beginner can start from an existing anime-style body/head instead of sculpting everything from scratch. The [character source catalog](../../../../references/character-source-catalog.md) links VRoid Hub, BOOTH CC0 authoring bases, Blender Studio Human Base Meshes and source-specific VRoid samples. Search `CC0`, `素体` (base body), `ベースメッシュ` (base mesh), `シェイプキー` (shape key), `猫耳` (cat ears), or `しっぽ` (tail); use the normal creator download and check the exact allowed use, modification, credit and redistribution permissions. Explicit CC0 is the easiest starting point for broadly reusable architecture. Free preview, limited-reference permission and a reusable editable base are different things.

**[measured]** In [Q2/e18](../../../../researches/Q2/e18/experiment.ipynb), Akane offers a complete economical skull and meaningful native expression controls, while Sick and GirlA deliberately omit posterior skin. Inspect the isolated bald head and structural body carrier, actual wire and boundary loops, real eye/lip cavities, neck interface, skin weights and native active shape keys before choosing a donor; test native poses if the design needs them. The audit is source qualification only, not a demonstrated transfer. Work with such a qualified starting cage or build a simple original one with the current tools; no paid generator or model-training step is required.

## Which drawing to believe

When panels disagree, choose the clearest supported view for each geometric feature and cross-check corresponding evidence in the other views. **[general]**

| Question | Believe |
|---|---|
| Widths, left or right side, eye spacing | Front |
| Depth of forehead, nose, chin and skull | Side |
| How square the head is, cheek line | 45° view |
| Back hair, coat back | Back |
| Pose and expression | Coherent film or key art, with stable sheet panels as cross-checks |

For one-sided items, confirm handedness using the front, back and visible asymmetric details in trustworthy views; choose one coherent placement in the shared rest model. An ambiguous panel is an opportunity to obtain a clearer view or retain an uncertainty band.

## Head

- With a film of the bald head turning once, start with [Head from a film](../head-face/head-from-film.md): one tool, what to read off which picture, how exact each number must be, and which report values are usual. Its outline score covers the silhouette outside the ears, so also look at the plain shape from several angles before you add ears or a rig. The entries below are its single steps and the cases beyond it. **[measured, [Q2/e17](../../../../researches/Q2/e17/experiment.ipynb)]**
- Describe it with rows of three numbers (half width, front, back) and let [`rows_from_views`](../../../../base/fit/section_rows.py) read them from the front and side outlines. This was about twice as close as an agent's hand tuning on those views, but no better at an unseen angle. **[measured, [Q7/e2](../../../../researches/Q7/e2/experiment.ipynb)]**
- For the initial envelope, isolate the skull outline from ears, keep the nose as a narrow ridge, and estimate squareness from one 45° outline. On three closed heads this beat both an ellipse and a fixed guess, clearly on one and slightly on two sample characters, where about 0.8% of height remained. A closed skull is the appropriate support for this section formula; two open Genshin face shells were off by 2 to 3% at untouched angles, motivating a separate open-surface representation when that design is desired. **[measured, Q7/e2]**
- Use a calibrated normal field to recover local facial relief after the silhouette blockout. Integrate slopes within continuous semantic regions, anchor their relative depths with trustworthy correspondences, and fit a coherent editable carrier to those cues. Three actual generated maps in [Q2/e9](../../../../researches/Q2/e9/experiment.ipynb) improved near-held visible depth 16.23→9.22 mm with exact known masks/cameras; the point reconstruction retained optical-layer seams. **[measured, Q2/e9]**
- These rows give a base form. Cut eye and mouth openings afterwards, following [topology and deformation](../head-face/base-carrier.md).
- For genuine generated sheets and turntables, use the row-based fit as a quick **coarse initializer**, registering source poses and separating the smooth whole-head envelope from semantic features. [Q7/e3](../../../../researches/Q7/e3/experiment.ipynb) found lower second-half registered outline errors with half a turn than with three frames on Pilot, Manju and Willow. With frozen frame angles only Willow gained, so an uneven turntable needs its angles measured first ([Q7/e4](../../../../researches/Q7/e4/experiment.ipynb)): AI turntables start slowly and run unevenly, and angles read by eye were 7 to 8° off on average. [`turntable_angles.py`](../../../../base/fit/turntable_angles.py) reads them from marks on the face and ears ([Q1/e5](../../../../researches/Q1/e5/experiment.ipynb)); use the frames it trusts. With measured angles half a turn beat three well-chosen frames on Manju, not on Willow or Pilot. Camera angles and lateral slides were optimized and ear rows excluded, so inspect the real clay, separate physical eye/ear/mouth structures and independent views before refining color. **[measured, Q7/e3]**
- If the bare shape shows horizontal bands, first try coupled surface smoothing on the existing level views. Fit the whole head as one smooth surface with [`outline_surface.py`](../../../../base/fit/outline_surface.py) and use `feature_smoothing` to keep the nose sharp. This about halved the bands on two sample characters; on a faceted low-poly head it did not pay off. Judge it in plain shading, because the outline score hardly changes. **[measured, [Q7/e4](../../../../researches/Q7/e4/experiment.ipynb)]**
- Keep enough source neck rows below the chin, solve head and neck as two forms, and join them in one loop with a rounded transition ([`head_neck.py`](../../../../base/fit/head_neck.py)): one surface around a centre point folds under the jaw. Then look at the exported file from below and from behind, where folds show first; the outline score hardly shows them. The study counted folds above 60° and had no held-out lower-neck rows for Pilot and Manju, so give the neck itself an extra look. **[measured, [Q2/e15](../../../../researches/Q2/e15/experiment.ipynb)]**
- When you paint a head from a front and a side picture, let one picture own each whole eye and remove the second copy from the other ([`paint_views.py`](../../../../base/fit/paint_views.py)). A join that crosses the eye corner draws it twice, and a join further out brings in ear and jaw lines. No level picture shows the underside of the chin: choose its colour on purpose and look at it from below. **[measured, [Q10/e4](../../../../researches/Q10/e4/experiment.ipynb)]**

## Eyes, mouth and ears

- Cut eyes and mouth along the lines traced on the front picture instead of deleting triangles, and put two edge loops around each opening ([`face_openings.py`](../../../../base/fit/face_openings.py)). Keep the eyes as separate pieces just behind the lid. How to trace them is described in [Head from a film](../head-face/head-from-film.md). Score iris and mouth apart from the silhouette on other registered frames. These static optical patches and mouth pocket are useful initial geometry; for animation add true globes, deformable lids and oral modules validated on posed native surfaces. **[measured, [Q2/e16](../../../../researches/Q2/e16/experiment.ipynb)]**
- Let the lids slide over the face instead of moving straight down, and test the way and not only the closed eye. Then look at the open mouth exactly from the side in plain shading. [Steps and tool](../head-face/face-motion.md). **[measured, [Q4/e13](../../../../researches/Q4/e13/experiment.ipynb)]**
- Set the eye back into a shallow socket. The upper lid should overhang the iris and cast a soft shade on it. **[general]**
- Keep eye white, iris, pupil, highlight and lashes as separate layers, so each can be moved or hidden. **[general]**
- Close the eye mostly with the upper lid, along a curve over the eyeball. A lid moved in a straight line cuts through the eye halfway. Check the half-closed pose. **[general]**
- Put two or three closed edge loops around the mouth and each eye. Without them corners tear or crease when they open. **[general]**
- Place the ear from the side view: usually between brow and nose base, just behind the middle of the head, tilted slightly back. Many drawings differ, so measure first. **[general]**
- **New character? Follow the [ear guide](../head-face/ears.md)**: one command, the points to mark by eye, how to check them and common mistakes. The bullets below say why.
- Use a physical pinna where the ear needs front and rear volume. Trace three loops in the side picture (outer edge, inner edge of the rolled rim, bowl), read from the front picture how far the ear stands out, and grow it out of the head with [`ear_shell.py`](../../../../base/fit/ear_shell.py). It cuts the head open under the ear and sews the gap, so head and ear are one surface. The shared command suits a selected single-primitive unrigged head with supported texture and attributes; recheck attachment and unrelated nodes. On two heads with known ears it was off by about 3% of the height of the ear. **[measured, [Q2/e14](../../../../researches/Q2/e14/experiment.ipynb)]**
- Get the swing of the ear right first: how far it stands out at each height. A flat plate with the right outline and swing scored almost as well as a full ear from new angles. Rim, hollow and bowl are for the look up close. **[measured, Q2/e14]**
- An ear hides the edge of the head, so a head computed from outlines comes out too wide beside it (about 7% on three characters). Trace the cheek line in front of the ear in the front picture and add it to the fit with `drawn_line` of [`outline_surface.py`](../../../../base/fit/outline_surface.py). **[measured, Q2/e14]**
- Remove the painted ear from the head texture on both sides before the real one goes on, or two ears show. The two ears of an AI turntable seldom sit at the same place, so look for the second one ([`ear_paint.py`](../../../../base/fit/ear_paint.py)). The back of the ear is not measured in any level picture; its thickness and root are a choice. **[seen on three characters, Q2/e14]**
- Starting points here: `base/model/orbital.ts`, `fixed-eye.ts` and `auricle.ts`.

## Hair

- Follow the [piece-first hair guide](../hair/layered-locks.md#hair-and-layered-strips): broad separate pieces, each with thickness, one tapered tip and a root buried in the scalp or liner. A dozen to twenty is a common start; the drawing and the checks decide the count. **[general]**
- For long hair, prefer source-traced independently editable flowing pieces on an observed shared envelope. The actual [Q3/e8](../../../../researches/Q3/e8/experiment.ipynb) 48-lock comparison improves visible tips versus one broad sheet and keeps movement cost small; untouched outline and physical contact still need work. An actual [Q3/e6](../../../../researches/Q3/e6/experiment.ipynb) two-role fringe comparison favors a close front strip with separate temple locks for edge agreement, while the joint visibility gate rejects. Build complete layered form first, then verify root/neck clearance and held silhouettes. **[measured, Q3/e6/e8]**
- [`layoutLocks`](../../../../base/neutral-study/hair-layout.mjs) places the first draft, and [`taperedLockData`](../../../../base/neutral-study/tapered-lock.md) makes each solid. Use the first layout as a blockout for choosing flow and spacing. Its 22-lock sample exports as clean closed solids and hides the back of the scalp from six cameras, while 77 of its 231 lock pairs still require clearance edits. **[measured]** Replace the curves with ones traced from the drawing, vary widths and lengths, separate the crossing pairs with the [crossing gate](../../../../base/qa/triangle-crossings.md), and compare at angles you kept aside while modeling.
- Shift outer locks half a step so they cover the gaps below. Mix wide, middle and thin locks; equal widths look like a comb. **[general]**

## Body, joints and hands

- Changing a finished base body is usually faster for a beginner than starting from nothing. Keep its edge layout, change proportions with named numbers, and check its licence before publishing. **[general]**
- Give every elbow, knee and finger joint at least three edge loops, better five, with one on the joint. **[general]**
- Use [`bendCorrection`](../../../../base/rig/bend-correction.mjs) as an angle-driven starting shape on a simple, well-weighted bend. [Q9/e2](../../../../researches/Q9/e2/experiment.ipynb) retained 98–99% of section depth at 90° on a real sleeve and trouser knee versus 72–71% with plain skinning; the stricter real native skin/sleeve study rejected new contacts despite volume gains. Sample inner cuts and persistent contact pairs, and give clothing or trims their own clearance support. Extra loops at the already-dense joints retained the original thinning. **[measured, Q9/e2]**
- Spread a wrist twist over one or two extra forearm bones instead of one joint. **[general]**

## Clothes

- Use [`edgeSheet`](../../../../base/garments/edge-sheet.mjs) to assemble a short local strip from accurate paired borders, with thickness, controlled folds and body clearance. Two actual [Q9/e3](../../../../researches/Q9/e3/experiment.ipynb) broad-wrap trials reject outline/contact targets. Prefer curved cross-sections or extra support rails for wider panels, estimate body capsule radii from the limbs themselves, and measure actual sewn-edge displacement and posed clearance. A fixed-axis arm-radius contrast removed most self crossings in the tested broad panels; the remaining silhouette and contact gates still matter. **[measured, Q9/e3]**
- Start tight clothes as a copy of the body surface moved outwards. Then hide or delete the skin that stays covered, which keeps it from poking through. **[general]**
- Check clearance in motion as well as in the rest pose: a crouch, raised arms and a turn show the contacts. **[seen]**

## Cartoon shading and ink

- A two-tone shader turns small bumps into graphic shade patches. [`softNormals`](../../../../base/drawing/soft-normals.mjs) offers a separately editable lighting-normal field on fixed geometry. Try partial, region-aware blending, keeping useful nose/jaw relief and physical normals on ears and neck. In the actual matched [Q10/e2](../../../../researches/Q10/e2/experiment.ipynb) two-role light sweep, the default reduced the worst shade jump but failed its Willow comparison against Laplacian smoothing; half strength reduced stray patches on both heads, while mixed nose relief also declined. The subsequent blind direct-light review preferred ordinary Laplacian on both roles (2.5/4 and 3.5/4 board votes); a second actual exported-head light sweep also rejected the full field, with zero nose-shadow directions (geometric 20/64). Compare the actual region, light sweep and feature readability before choosing a field.
- For full control, bake a face shadow map: the light angles at which each point turns bright and dark. `shadowIntervals` makes a first version to paint over. Points facing forward need only the second number. **[general]**
- Use [`outlineShell`](../../../../base/drawing/outline-shell.mjs) to move copies of split corners together and control screen width. On two actual [Q10/e3](../../../../researches/Q10/e3/experiment.ipynb) heads the physical torn corners fell 420/110→0, yet contact occlusion still broke the line and shell triangles added substantial cost. Inspect true neighboring-part contact and false ink at eye, lip and lock-tip zones; use selective authored or image-space ink where the shell is obscured. **[measured, Q10/e3]**
- Draw the outer line thicker than inner lines, thin it towards lock tips, and tie its width to screen size with limits. **[general]**

## Check the exported file

Check the file you hand over as well as the numbers in memory. [`mesh_report.py`](../../../../base/qa/mesh_report.py) reads a GLB back and counts holes, zero-size triangles, folds, wrongly turned faces and self crossings, with node and rest-pose transforms applied: `python base/qa/mesh_report.py MODEL.glb --check`. Open sheets such as an eye lid fail `--check` on purpose; read the counts instead.

## Order of work

1. Settle contradictions between drawings, and proportions in head heights.
2. Bare head from rows, checked at front, side and 45°.
3. Body and joints, checked in a bend.
4. Eyes, mouth and ears.
5. Hair in layers, then clothes.
6. Shading and ink last, since they can hide a wrong shape.
7. After every step, overlay the drawing in red and compare the number with the last round.
