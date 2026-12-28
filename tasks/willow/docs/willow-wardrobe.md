# Willow: the travelling wardrobe

The initial travelling-wardrobe study established a second character on the shared no-Clay Three.js host, skeleton, anatomical fields and pattern tools. It began with a fitting socket at the Head joint; subsequent Willow work added the editable head, hair, optics and expressions. The present research prioritizes head and hair; cloth work remains a preserved prior technical milestone.

## Try it

From the repository root (Node 20+):

```sh
npm ci
npm run willow:build       # open dist/willow/willow-wardrobe.html; offline orbit viewer
npm run willow:test        # weights, deformations and garment clearance samples
npm run willow:export      # dist/willow/willow-wardrobe.glb, current complete rig and clips
```

Open the built viewer for registered static and motion comparisons. The [current role entry](../README.md) and [shared checkpoint workflow](../../../skills/design-to-3d/references/qa-export-tools/checkpoints.md) cover actual model capture, contours and independent reload. The build is independent of reference images or video.

## What to edit

- `tasks/willow/profile/wardrobe.ts`: named palette and measured dimensions. Copy the
  default, change its palette, skirt widths/depths, sleeve sections, neckline or
  boot/shorts proportions, and pass it to `makeWillow(profile)`. Keep heights
  in the Pilot rig's metre-based bind space. For a new stature, recalibrate
  both the rig and its anatomical fields; role-specific fitting remains explicit.
- `base/garments/pattern.ts`: skinning, shell thickness and cord construction
  independent of this character. Physics is not required for the static check poses.
- `tasks/willow/cloth/wardrobe.ts`: front-gathered chemise, eight-panel stays, joined
  bifurcated shorts, crossed hip belts, two lined open coat panels, sleeves,
  shoulder insert, soft boots with cuff ties, wrap straps and soles. The
  fitted surfaces are three-dimensional at all camera angles. The skin is
  extended under visible openings, not a separate complete undressed body.
- `tasks/willow/pose/poser.ts`: four static fitting poses (standing, stride, raised
  arm and two-handed offer). Coat panels are weighted to twelve three-joint
  chains so motion can be authored independently. See the separate continuous cloth motion study below.

The profile regression bakes an alternative garment cut: wider skirt, higher
shorts and boot openings, and another coat colour. It verifies the measured
changes, unchanged anatomical joint positions and byte-identical hand and blouse positions.
The independent mantle controls reposition themselves to the new cut.
The viewer uses the exported colours with a restrained two-tone wash and
screen-space pen edges; these live ink effects are not baked into the GLB.

## Visual checks

In the original wardrobe study, source-film frames informed the low shoulder roll, bare collarbone, fitted
dark bodice and gathered linen, shorts, crossed belts, long split/open blue-grey
coat and soft turned-down boots. The secondary turnaround informed partly
hidden back and seam construction. Check front, back, both three-quarters and
profile before accepting a change. The moving reference and the static
fitting poses are **not** registered digital doubles.

The automated fit check samples the **deformed vertices**, not just the
undeformed pattern dimensions: 21 front blouse-to-body probes and up to 96
probes near the paired short hems per pose. Each displacement is signed along
the underlying skinned surface normal; a nonpositive clearance fails. These
samples and the turntable catch local common fit errors, not all possible
intersections for arbitrary movement.

## Continuous cloth

`tasks/willow/cloth/springs.ts` passes an open ring of twelve skirt ribs and four
short sleeve-fold pendants to the original Pilot `base/motion/springs.ts`.
The shared solver has damped springs, constant bone lengths, leg-volume
clearance, separation of neighboring chains, and gradual sinking.
`base/garments/textile.ts` documents the reusable material parameter type
and Pilot's original heavy-coat calibration. Willow's lighter textile
settings and shell thicknesses live in `tasks/willow/profile/wardrobe.ts`.

The original spring API still works unchanged; an optional weather argument
adds world-space air velocity (m/s), or switches off its ambient breeze.
The optional radial slack adds a one-sided length-preserving guard on each
rib against inward wind pressure; untouched legacy Pilot uses neither option.
Call `garmentMotion` once with the model in bind pose and then advance
its solver after posing the anatomy. The demo turns, steps and settles
over five seconds at a fixed 120 Hz simulation step. The player supports
live wind adjustment, camera rotation and reproducible time seeking.
The GLB includes a 30 Hz baked still-air motion clip along with four static
poses; arbitrary live wind requires the runtime solver. This is an
art-directed bone-based cloth model, not a full finite-element fabric
simulation. No new dependencies or baked reference images are required.

Play the continuous cloth sequence in `dist/willow/willow-wardrobe.html` and inspect front, back and both obliques at the same sampled pose/time. `npm run willow:test` invokes the actual profile and motion checks. The prototype video-capture script belonged to the older fitting room; the current [checkpoint workflow](../../../skills/design-to-3d/references/qa-export-tools/checkpoints.md) provides the shared capture convention.

The same top-level role layout is used for the reference and working characters: `profile` owns parameters, `pose` the authored skeleton and hand measurements, `model/character.ts` the entry point, `cloth` the garment construction and spring associations, `motion` the demonstration, and `preview` the individual presentation. The Willow body measurements begin with the already accepted silhouette; they are independently owned, so reference proportions and glove maps stay independent of Willow. Reusable shape, weight, skeleton and spring primitives are imported from `base`. Neither the shared base nor the Willow bundle imports Pilot assets.


## Standalone acceptance
Run `npm test`, `npm run willow:test`, `npm run willow:build` and `npm run willow:export` from the repository root. The Willow entry graph resolves shared base and this role, independently of Pilot. Prior isolated integration proved both role builds and six image-identical static views.

## Shared hand construction
The measured palm, finger pose and material are independently owned by tasks/willow/profile/hand.ts. The role model calls base/model/hand.ts for actual implicit geometry, mirrored winding and joint weights. Regression on the original full skinned GLB (all five fitting/motion clips) was byte-identical across extraction. The asset-free fixture tests separate palm width and material changes.

## Shared neutral body and fitting
Role-owned cross sections and anatomical anchors live in tasks/willow/profile/body.ts. The shared base/model/body.ts field supplies garment rims, body/arm/leg surfaces and upper-body weighting. The full Willow export and reference Pilot export were byte-identical before and after extraction; a separate neutral fixture widens the torso while leaving arms and legs unchanged.
