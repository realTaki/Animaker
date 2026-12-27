# Reference inputs — Pilot

Private, role-specific reference archive. These are *inputs*: original creator references, separately generated design studies/turntables, or explicitly labelled source-only stills and crops. They are not proof of recovered 3D geometry. Do not train shared methods on the final evaluation concept; do not redistribute proprietary third-party media or this private dataset. Source copyrights and attribution remain with their owners.

- `design/`: original visual source or primary seed. Generated source seeds are marked.
- `views/body/`, `views/head-with-hair/`, `views/head-bald/`: reference drawings and selected stills, not our actual model renders.
- `turntables/`: video-only inputs. Segment metadata locates distinct studies when a single original contains several rotations.
- `topology/`: designer-directed/generated edge-flow illustrations, not actual validated mesh connectivity.
- [manifest.json](manifest.json): actual file hashes, provenance, known transformation, nominal angles and uncertainty.

No agent-produced model/GLB, OpenCV mask, fitted coordinates, QA overlay, render, or technical diagnostic is stored here. Role implementation and calibration remain in their existing `reference/` or `scratch/` directories; reusable code stays in `base/`; shared skill source remains `skills/`. Missing items remain explicit until real reference inputs arrive. Additional frames can be decoded from the preserved silent videos; no duplicated full frame sequence is needed. The current research scope is head/hair; body input storage does not restart clothing/body work.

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
- [turntables/gemini-head-hair-earlier.mp4](turntables/gemini-head-hair-earlier.mp4): Intended hair turntable, actual nonuniform and not calibrated.

## Missing or unresolved

- **independent original source film**: Not located. Original creator authored static concept/normal sheets verified; the Gemini files are not originals.
- **rotation coverage**: Hair/bald/body intended coverage is present; verify measured camera/poses before accepting as full consistent 360.
