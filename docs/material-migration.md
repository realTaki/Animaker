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

## Geometry-controlled optional pen

`base/drawing/illustration.ts` preserves the original colour-only outline and fill behaviour by default. The optional `group(mesh)` callback supplies stable, semantic IDs for real geometry; e.g. a hair mass and its actual fine stroke meshes may share a group. The renderer draws actual posed opaque surfaces into a nearest-depth/ID pass using ordinary skinning, then samples depth discontinuities (in model/world units) and material-independent group boundaries. A uniformly slanted surface is not itself a depth break. Role-specific line tint, width (pixels), strength, depth threshold and key-light direction stay in the role; there is no angle-specific vertex manipulation. The optional world-space key for `illustratedFill` changes colour only. Neither preview pass is baked into the neutral standard GLB.

The optional physical pass requires a regular perspective or orthographic camera with positive finite near/far and ordinary opaque Three.js meshes with unchanged vertex/depth behaviour. Transparent/cutout/transmissive surfaces, shader vertex deformation, reversed/logarithmic depth, stencil writes, custom depth behavior, override material and scissor operations need a separate matching adapter; unsupported inputs are rejected rather than drawn with incorrect IDs. The pass restores material identity and caller render-target/autoClear settings on success or failure. Internal colour/ID targets clear independently; final composite respects caller autoClear. When layers should not be outlined separately, group related surfaces explicitly instead of disabling geometry checks. This is a screen-space illustration method, not a self-intersection detector or automatic art-direction solution.

Run `node tools/qa/build-material-preview.mjs`, load `dist/material-web.html` in a browser with actual WebGL, and run `window.physicalPenFixture()`. The synthetic opaque scene uses identical colour with a depth break and a separate coplanar semantic seam; measured line blackening must occur with unchanged alpha. It also checks material/scene identity, compositing into an existing target, state restoration on exceptions, invalid inputs and transparency/transmission rejection. The ordinary shader/fill/material contract remains covered by `npm test`. Real role verification should compare the exact same imported GLB and camera with the legacy colour-only pass and the optional physical pass; keep silhouettes and geometry evidence separate from shading.
