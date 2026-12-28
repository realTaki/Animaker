# Willow G30 layered groom study

The current visual study builds 27 independently editable closed clumps (18,216 triangles) from the actual Willow turntable. The latest combined preview uses the exact current 00f8 head; whole-character art, body and rig remain in progress.

## Source-driven layering and terminal curves

Follow the major visible flow first: source F599/F379 shows a short rear-center feather above a lower S-wave, and F239 a thin central secondary fringe beside the main sweep. Retain the independent upper crown sector, taper it toward its visible source bounds, and attach the lower curl and secondary sweep to their actual parent crown/rail vertices. Use projected triangle overlap and affine depth envelopes to assign the adjacent layers robustly. The actual XY silhouette, root/tip positions and existing overall flow can stay intact when depth separation changes. Shape terminal curls with bounded cubic Bézier rails and tangent-aligned crescent sections; compare the whole groom before choosing a finely tapered endpoint.

The source-guided G30 retains the G21 actual strict counts (88 hair/hair and 18 self crossings, zero hair/head crossings). The near iris remains visible in both profiles. Twenty-eight near-visible crossing pairs are the actual cowlick attachment; further overlapping strands and soft expressive tips deserve refinement. The controlled hair-only comparison uses the original same earlier FB7 head; the actual current combined 00f8 head attachment also has zero measured strict contacts.

| Actual diagnostic | G21 | G30 |
|---|---:|---:|
| Side source coverage, +90° / −90° | 89.98% / 95.87% | 90.71% / 96.70% |
| Lower rear silhouette IoU | .83381 | .83360 |
| +45° outer/inner contour MAE | 12.01 / 7.65 px | 8.98 / 6.53 px |
| Closed clumps | 25 | 27 |

The generated source directions are approximate. The independent ordinary visual review prefers the local rear/lower layer transitions and terminal differentiation in G30. Source hair remains finer and softer. The longer G31 taper loses silhouette and introduces spiked ends, while G32 produces little visible change and a slight support loss; retain G30 for the next artistic pass.

## Reproduce

The [input receipt](inputs-receipt.json) pins the source video, earlier exact FB7 head and geometry gate. Use the repository's Node dependencies and Python environment:

```sh
python tasks/willow/studies/segmented-groom/replay.py \
  --head-mesh /path/to/continuous-face-features-mesh.json \
  --head-glb /path/to/continuous-ear-portable.glb \
  --out /path/to/new-groom-output
```

The build generates the original G28-pre source controls, separates central layer depth, applies the selected G30 terminal curves and exports the ordinary/pigment geometry. Independent replay verified all 12 source crops and all five original intermediate controls and final GLBs byte for byte. See [replay](evidence/owner-replay-receipt.json), [selection](evidence/G30-selection-receipt.json), [geometry](evidence/geometry-audit-G30.json), [source/geometry](evidence/G21-G30-source-geometry-measurements.json) and [current combined head contact](evidence/G30-head00f8-attachment-contact.json). The actual previous control set and source files remain in the [G21 checkpoint](https://github.com/realTaki/animake/tree/687e34c07f04ee88590674b1ea79a7d4801697f6/tasks/willow/studies/segmented-groom).
