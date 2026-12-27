# Reference inputs — Manju

Private, role-specific reference archive. These are *inputs*: original creator references, separately generated design studies/turntables, or explicitly labelled source-only stills and crops. They are not proof of recovered 3D geometry. Do not train shared methods on the final evaluation concept; do not redistribute proprietary third-party media or this private dataset. Source copyrights and attribution remain with their owners.

- `design/`: original visual source or primary seed. Generated source seeds are marked.
- `views/body/`, `views/head-with-hair/`, `views/head-bald/`: reference drawings and selected stills, not our actual model renders.
- `turntables/`: video-only inputs. Segment metadata locates distinct studies when a single original contains several rotations.
- `topology/`: designer-directed/generated edge-flow illustrations, not actual validated mesh connectivity.
- [manifest.json](manifest.json): actual file hashes, provenance, known transformation, nominal angles and uncertainty.

No agent-produced model/GLB, OpenCV mask, fitted coordinates, QA overlay, render, or technical diagnostic is stored here. Role implementation and calibration remain in their existing `reference/` or `scratch/` directories; reusable code stays in `base/`; shared skill source remains `skills/`. Missing items remain explicit until real reference inputs arrive. Additional frames can be decoded from the preserved silent videos; no duplicated full frame sequence is needed. The current research scope is head/hair; body input storage does not restart clothing/body work.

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
