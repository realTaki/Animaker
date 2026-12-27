# Material and rendering migration

Based on source inspection of the original upstream Anime Pilot and the retained Pilot role. The source remains under its MIT notice.

| Original source | Animaker scope | Status |
|---|---|---|
| prompt/README.md, prompt/character and scene | skills/design-to-3d reusable acquisition briefs | methodology extracted; role art excluded |
| player/toon.ts | base/drawing/paint-kinds, light, toon-program; base/web/shader-host | reusable vertex skinning, material classes, tintable bands, cloth shade, specular/rim, light response extracted; Pilot face/groom code stays role |
| player/face.ts, projections and hair/ink | base/drawing and base/fit | reusable projection/lattice/stroke guides already preserved; measured face, fringe and palette remain role |
| models/shade.ts | base/model/contact-shade | no-Clay configurable contact-shadow bake |
| web/willow-ink.ts | base/drawing/illustration | shadow tint parameter and real scene pen pass; role supplies tint |
| models/coat.ts, draw and spring lifecycle | base/garments/pattern, textile and base/motion/springs | retained procedural pattern and motion operators; cut/anchor and textile specs remain roles |
| paint/{coat,torso,hair,legs}.ts and tools/{coat,legs}_prints.py | reference/pilot/drawing, texture and tools | hold original per-role UV maps, pattern masks and painted curves; do not copy coordinates tied to one body, emblem or explicit color map into base |

The reusable toon program accepts decoration and finish GLSL; the role can provide its own textures and UV contract. View-conditioned drawing and optional outlines are separate from neutral geometry. Do not imply that a shader material is portable in a standard GLB.
