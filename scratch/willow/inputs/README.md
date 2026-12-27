# Reference inputs — Willow

Private, role-specific reference archive. These are *inputs*: original creator references, separately generated design studies/turntables, or explicitly labelled source-only stills and crops. They are not proof of recovered 3D geometry. Do not train shared methods on the final evaluation concept; do not redistribute proprietary third-party media or this private dataset. Source copyrights and attribution remain with their owners.

- `design/`: original visual source or primary seed. Generated source seeds are marked.
- `views/body/`, `views/head-with-hair/`, `views/head-bald/`: reference drawings and selected stills, not our actual model renders.
- `turntables/`: video-only inputs. Segment metadata locates distinct studies when a single original contains several rotations.
- `topology/`: designer-directed/generated edge-flow illustrations, not actual validated mesh connectivity.
- [manifest.json](manifest.json): actual file hashes, provenance, known transformation, nominal angles and uncertainty.

No agent-produced model/GLB, OpenCV mask, fitted coordinates, QA overlay, render, or technical diagnostic is stored here. Role implementation and calibration now share this character’s `scratch/willow/` directory; reusable code stays in `base/`; canonical shared skill source remains `skills/`. Missing items remain explicit until real reference inputs arrive. Additional frames can be decoded from the preserved silent videos; no duplicated full frame sequence is needed. The current research scope is head/hair; body input storage does not restart clothing/body work.

## Files currently present

- [design/concept-seed-from-film.png](design/concept-seed-from-film.png): Early shot, nominal 0.10s; pose/angle not calibrated
- [design/generated-front-concept.png](design/generated-front-concept.png): Single full-body face-forward illustration; no calibrated camera.
- [design/original-source-film.mp4](design/original-source-film.mp4): Original moving/posing character scene, not a calibrated rotation.
- [topology/generated-face-and-hair-flow.png](topology/generated-face-and-hair-flow.png): Front, three-quarter, profile and hair-flow schematic.
- [views/body/full-body-four-view.png](views/body/full-body-four-view.png): Four visible drawings: front, oblique, side, back; not calibrated camera
- [views/head-bald/generated-eight-view.png](views/head-bald/generated-eight-view.png): Eight nominal directions; cardinal views visible but 135 and 225 appear to repeat same rear-facing side; do not count as opposite observations.
- [views/head-bald/inferred-neutral-eight-view-v2.png](views/head-bald/inferred-neutral-eight-view-v2.png): Eight labelled directions; 135 repeats front-oblique; 225 uncertain; no calibrated physical camera.
- [views/head-with-hair/early-hair-and-bald-five-view.png](views/head-with-hair/early-hair-and-bald-five-view.png): Both rows labelled 0/30/60/90/180; opposite side missing; actual not calibrated
- [views/head-with-hair/generated-eight-view.png](views/head-with-hair/generated-eight-view.png): Eight nominal directions 0–315 by 45°, opposite profiles and rear obliques visibly represented; not camera calibrated.

## New user-supplied Gemini alternatives (2026-12-27)

- [Full-body four-view A](views/body/gemini-four-view-alternative-a.jpg) and [B](views/body/gemini-four-view-alternative-b.jpg): independent alternative design sheets, with nominal front/both profiles/back and differing proportions, eye styles, hair and cape details. Do not treat them or the older GPT sheet as one calibrated subject. Front/back in both new sheets depict sword on the wearer’s left; the opposite profile may hide the sword/scabbard or show only the hilt, so its visibility is uncertain. The older GPT sheet has an apparent near-side scabbard discrepancy; compare actual observed chirality, do not mirror images automatically.
- [Bare-head frontal seed](views/head-bald/gemini-bald-front-seed.jpg) and [head-with-hair frontal seed](views/head-with-hair/gemini-with-hair-front-seed.jpg): distinct, single nominal front images for possible later reference generation, not new multiview or video.

All four original JPEGs are stored byte-for-byte. Original film, historical role inputs and earlier AI design variants remain intact; the alternatives are not training data or true 3D camera measurements.

## Missing or unresolved

- **independent original static concept**: No independent artist-authored static design located. Original film, directly selected source seed, and new independently generated front concept present.
- **full body four view coverage**: Historical inferred sheet is incomplete; the new alternatives provide both nominal profile directions, but shape/style and actual chirality/camera consistency are not established.
- **head with hair turntable**: Missing.
- **head bald turntable**: Missing.
- **full body turntable**: Missing.
- **head bald view coverage**: Generated multiview sheets have nonuniform/repeated rear-oblique labels; 225 may repeat 135. A new frontal seed does not add missing side/rear observations.
