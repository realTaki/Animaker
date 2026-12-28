# Reference inputs — Pilot

Reference inputs for the Pilot character study (upstream concept/normal sheets, generated multi-view sheets, topology sketch, and turnaround videos).

- `design/`: concept seeds and source stills/clips.
- `views/body/`, `views/head-with-hair/`, `views/head-bald/`: multi-view reference sheets.
- `turntables/`: turnaround video inputs.
- `topology/`: conceptual edge-flow sketches.
- [manifest.json](manifest.json): file hashes, source notes, nominal angles, and known view anomalies.

Keep generated models, masks, renders, and diagnostics under `dist/` rather than here.

## Files currently present

- [design/1-bust-turnaround.webp](design/1-bust-turnaround.webp): author bust turnaround
- [design/2-side-normal.webp](design/2-side-normal.webp): author side normal reference
- [design/3-side.webp](design/3-side.webp): author side
- [design/4-front-normal.webp](design/4-front-normal.webp): author front normal reference
- [design/5-front.webp](design/5-front.webp): author frontal concept
- [design/6-back-normal.webp](design/6-back-normal.webp): author back normal reference
- [design/7-back.webp](design/7-back.webp): author back
- [design/9-bust-turnaround-normal.webp](design/9-bust-turnaround-normal.webp): author bust normal reference
- [views/body/full-body-four-view.png](views/body/full-body-four-view.png): Four labelled A-pose body directions; actual angles not calibrated
- [views/head-with-hair/head-eight-view.png](views/head-with-hair/head-eight-view.png): Eight labelled horizontal directions; actual angles not calibrated
- [views/head-bald/bare-eight-view.png](views/head-bald/bare-eight-view.png): Eight labelled horizontal directions; actual angles not calibrated
- [topology/bare-head-quad-flow-guide.png](topology/bare-head-quad-flow-guide.png): Front, three-quarter, profile, back; actual angles not calibrated
- [turntables/gemini-head-hair-bare-body.mp4](turntables/gemini-head-hair-bare-body.mp4): Intended three separate near-360 studies; visible front, side, back directions; angles not uniform/calibrated and some abrupt changes.
- [turntables/gemini-head-hair-earlier.mp4](turntables/gemini-head-hair-earlier.mp4): Intended hair turntable, actual nonuniform and not calibrated. Near-identical to the first 240 frames of the combined video (median pixel error 1.545/255, matching timestamps); count as one video observation pending independent generation provenance.

## Missing or unresolved

- **independent original source film**: Not located. Original creator authored static concept/normal sheets verified; the Gemini files are not originals.
- **rotation coverage**: Hair/bald/body intended coverage is present; verify measured camera/poses before accepting as full consistent 360.

## Registered head normal/depth guidance (2026-12-28)

Actual generated geometry-prior inputs for the same bare-head source views. Exact [shared generation prompts, source frames, conventions and hashes](../../geometry-guidance-provenance.json); source yaw is estimated and output registration can drift. The original generated files are preserved once.

- [Camera-space normal map (three-view sheet)](views/head-bald/normal-map-three-view.png): three-panel source order: front, oblique, profile; source estimated yaw 0.00°, -39.61°, -90.00°.
- [Relative depth map (three-view sheet)](views/head-bald/depth-map-three-view.png): three-panel source order: front, oblique, profile; source estimated yaw 0.00°, -39.61°, -90.00°.

See the [registered guidance map contract](../../README.md#registered-guidance-maps) and [paired shape-cue study](../../../researches/Q2/e12/README.md); these are predicted inputs for testing, not measured normal/depth truth.
