# Reference inputs — Willow

Private, role-specific reference archive. The *modeling inputs* are separately generated design studies, reference views and turntables. The optional historical source seed still is retained for design provenance only, not as a modeling observation. They are not proof of recovered 3D geometry. Do not train shared methods on the final evaluation concept; do not redistribute proprietary third-party media or this private dataset. Source copyrights and attribution remain with their owners.

- `design/`: generated concept seed and explicitly labelled optional source-provenance still.
- `views/body/`, `views/head-with-hair/`, `views/head-bald/`: reference drawings and selected stills, not our actual model renders.
- `turntables/`: video-only inputs. Segment metadata locates distinct studies when a single original contains several rotations.
- `topology/`: designer-directed/generated edge-flow illustrations, not actual validated mesh connectivity.
- [manifest.json](manifest.json): actual file hashes, provenance, known transformation, nominal angles and uncertainty.

No agent-produced model/GLB, OpenCV mask, fitted coordinates, QA overlay, render, or technical diagnostic is stored here. Role implementation and calibration now share this character’s `scratch/willow/` directory; reusable code stays in `base/`; canonical shared skill source remains `skills/`. Missing items remain explicit until real reference inputs arrive. Additional frames can be decoded from the preserved silent videos; no duplicated full frame sequence is needed. The current research scope is head/hair; body input storage does not restart clothing/body work.

## Files currently present

- [design/concept-seed-from-film.png](design/concept-seed-from-film.png): Optional provenance still from the historical film, nominal 0.10s; not a modeling observation.
- [design/generated-front-concept.png](design/generated-front-concept.png): Single full-body face-forward illustration; no calibrated camera.
- [topology/generated-face-and-hair-flow.png](topology/generated-face-and-hair-flow.png): Front, three-quarter, profile and hair-flow schematic.
- [views/body/full-body-four-view.png](views/body/full-body-four-view.png): Four visible drawings: front, oblique, side, back; not calibrated camera
- [views/head-bald/generated-eight-view.png](views/head-bald/generated-eight-view.png): Eight nominal directions; cardinal views visible but 135 and 225 appear to repeat same rear-facing side; do not count as opposite observations.
- [views/head-bald/inferred-neutral-eight-view-v2.png](views/head-bald/inferred-neutral-eight-view-v2.png): Eight labelled directions; 135 repeats front-oblique; 225 uncertain; no calibrated physical camera.
- [views/head-with-hair/early-hair-and-bald-five-view.png](views/head-with-hair/early-hair-and-bald-five-view.png): Both rows labelled 0/30/60/90/180; opposite side missing; actual not calibrated
- [views/head-with-hair/generated-eight-view.png](views/head-with-hair/generated-eight-view.png): Eight nominal directions 0–315 by 45°, opposite profiles and rear obliques visibly represented; not camera calibrated.

## Historical design inspiration (not a modeling input)

The original [@nbykos Kling AI film](https://x.com/nbykos/status/2133852341086699979) inspired Willow's visual design; it is a moving/posing scene, not a calibrated turntable. It is not a current input. The manifest's separate `design_inspiration` record preserves source attribution, original SHA-256 and the verified silent archival copy's SHA-256, byte size and 361 decoded frames. The creator-film bytes were removed from reachable main history; the manifest retains their former provenance and original public source link. The separately supplied Gemini reference video remains an input. All formal modeling views and turntable sequences are independently generated references.

## New user-supplied Gemini alternatives (2026-12-27)

- [Full-body four-view A](views/body/gemini-four-view-alternative-a.jpg) and [B](views/body/gemini-four-view-alternative-b.jpg): independent alternative design sheets, with nominal front/both profiles/back and differing proportions, eye styles, hair and cape details. Do not treat them or the older GPT sheet as one calibrated subject. Front/back in both new sheets depict sword on the wearer’s left; the opposite profile may hide the sword/scabbard or show only the hilt, so its visibility is uncertain. The older GPT sheet has an apparent near-side scabbard discrepancy; compare actual observed chirality, do not mirror images automatically.
- [Bare-head frontal seed](views/head-bald/gemini-bald-front-seed.jpg) and [head-with-hair frontal seed](views/head-with-hair/gemini-with-hair-front-seed.jpg): distinct, single nominal front images for possible later reference generation, not new multiview or video.

All four original JPEGs are stored byte-for-byte. Earlier AI design variants remain intact; the alternatives are not training data or true 3D camera measurements.

## User-supplied Gemini turntable (2026-12-27)

[One continuous visual-only MP4](turntables/willow-gemini-turntable-silent.mp4) contains all 720 actual video frames (1280 × 720, 24 fps, 30 s). The two genuine content cuts are at frame 239 (9.958 s) and 479 (19.958 s); the [manifest](manifest.json) records the precise half-open ranges and input provenance. Do not count time as calibrated yaw.

- Frames **[0, 239)**: bare head and shoulders; both lateral directions, rear and approximate frontal return.
- Frames **[239, 479)**: head with hair; front, both sides, rear and front return; some hair ends or top may be cropped.
- Frames **[479, 720)**: clothed body turn; both sides and back are visible, but lower legs/feet are cropped. This is not complete foot coverage.

The near-frontal body views initially and at the end depict the sword on the wearer’s left, but hair, body proportions, folds and framing drift. Adjacent frames 568–569 (23.667–23.708 s) show an abrupt cowlick/rear-lock silhouette change, coat-edge change and a button-like mark becoming visible on the cuff. These are actual observed AI temporal inconsistencies, not proof of a physical 3D mesh topology change. Preserve all frames including disputed details; treat visibility, shape/style drift and pose/camera changes separately.

The original source bytes, including AAC audio, remain in the original private archive and exact historical Git commit recorded in the manifest. The canonical visual file uses lossless H.264 stream copy without audio, with identical video packet payloads, PTS/DTS, durations and all decoded frame bytes/timestamps (720/720). No frames were removed, synthesized, flipped, smoothed or selected away. No diagnostic boards are stored here.

## Missing or unresolved

- **independent original static concept**: No independent artist-authored static design located. Historical film provenance is recorded separately; the optional source still and independently generated front concept remain present.
- **full body four view coverage**: Historical inferred sheet is incomplete; the new alternatives provide both nominal profile directions, but shape/style and actual chirality/camera consistency are not established.
- **head with hair turntable**: Present; nominal directions only and variable visibility.
- **head bald turntable**: Present; nominal directions only.
- **full body turntable**: Clothed turn present, but feet/lower-leg coverage is missing. The third study also has temporal detail and camera/framing inconsistencies.
- **head bald view coverage**: The actual clip includes side/rear directions; earlier still sheets have nonuniform/repeated rear-oblique labels (225 may repeat 135). These remain uncalibrated and potentially inconsistent.
