# Reference inputs — Manju

Reference inputs for the Manju character study (creator clip/stills, generated design/multi-view sheets, topology sketch, and Gemini turnaround videos).

- `design/`: concept seeds and source stills/clips.
- `views/body/`, `views/head-with-hair/`, `views/head-bald/`: multi-view reference sheets.
- `turntables/`: turnaround video inputs.
- `topology/`: conceptual edge-flow sketches.
- [manifest.json](manifest.json): file hashes, source notes, nominal angles, and known view anomalies.

Keep generated models, masks, renders, and diagnostics under `dist/` rather than here.

## Files currently present

- [design/concept-seed-from-hair-turntable.png](design/concept-seed-from-hair-turntable.png): Frontal view selected from input video
- [design/creator-original-character-result.mp4](design/creator-original-character-result.mp4): Creator-produced reference/result at freely changing angles/pose; not a controlled turntable.
- [design/generated-front-concept.png](design/generated-front-concept.png): Single isolated A-pose front; no calibrated camera.
- [topology/generated-face-and-hair-flow.png](topology/generated-face-and-hair-flow.png): Front, three-quarter, profile and hair-volume/lock schematic.
- [turntables/gemini-bald-bust.mp4](turntables/gemini-bald-bust.mp4): Intended bald-head/bust 360; 240 frames; direction drift/repeated side and missing reliable opposite-side coverage.
- [turntables/gemini-full-body-with-hair.mp4](turntables/gemini-full-body-with-hair.mp4): Intended full-body A-pose with hair 360; 240 frames, actual angles inferred only.
- [views/body/generated-four-view.png](views/body/generated-four-view.png): Front, left profile, back, right profile present; nominal directions, no camera calibration.
- [views/head-bald/front-from-turntable.png](views/head-bald/front-from-turntable.png): Frontal view selected from input video
- [views/head-bald/generated-eight-view.png](views/head-bald/generated-eight-view.png): Eight labelled directions 0–315 by 45° appear plausibly distinct; no physical camera or consistency verified.
- [views/head-bald/source-head-views.jpg](views/head-bald/source-head-views.jpg): Selected approximate views at displayed 0/1.75/2.625/3.25/5.75s
- [views/head-with-hair/generated-eight-view.png](views/head-with-hair/generated-eight-view.png): Labels 0–315 by 45°; both profiles represented, 135/225 and possibly 45/315 same-side repetition; not reliable eight-angle coverage.
- [views/head-with-hair/source-head-views.jpg](views/head-with-hair/source-head-views.jpg): Selected approximate views at displayed 0/2.02/3.15/4.45/5.75s

## Missing or unresolved

- **independent original static concept**: No independent artist-authored static design located. Original creator video and directly selected seed plus independent generated front concept present.
- **head with hair turntable**: Missing isolated head-with-hair turntable; full-body with hair and bald-bust rotations present.
- **rotation coverage**: Existing generated video directions uncertain/repeated, notably bald; verify opposite-side coverage. New head-with-hair generated views repeat apparent rear side and possibly front oblique; not eight reliable independent observations.

## Registered head normal/depth guidance (2026-12-28)

Actual generated geometry-prior inputs for the same bare-head source views. Exact [shared generation prompts, source frames, conventions and hashes](../../geometry-guidance-provenance.json); source yaw is estimated and output registration can drift. The original generated files are preserved once.

- [Camera-space normal map (frame 0)](views/head-bald/normal-map-f000.png): single source frame 0; source estimated yaw 0.00°.
- [Camera-space normal map (frame 40)](views/head-bald/normal-map-f040.png): single source frame 40; source estimated yaw -38.01°.
- [Camera-space normal map (frame 176)](views/head-bald/normal-map-f176.png): single source frame 176; source estimated yaw -90.00°.
- [Relative depth map (three-view sheet)](views/head-bald/depth-map-three-view.png): three-panel source order: front, oblique, profile; source estimated yaw 0.00°, -38.01°, -90.00°.

See the [registered guidance map contract](../../README.md#registered-guidance-maps) and [paired shape-cue study](../../../researches/Q2/e12/README.md); these are predicted inputs for testing, not measured normal/depth truth.
