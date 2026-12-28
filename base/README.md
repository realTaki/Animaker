# Reusable character library
- **model**: implicit surfaces, polygon construction, seams, neutral jaw and strand curves.
- **rig**: template skeleton and a local-unit, camera-parent-independent head frame.
- **drawing**: typed face projection, mixed-angle lattice, eyelid construction/interpolation, outline, common paint codes and light model.
- **motion**: spring chains and a loop clock. Character poses, colliders and authored hair rest lengths belong to a character.
- **fit**: numerical registration, regularized cage fitting, eyelid fitting and structured validation. These tools consume measured point JSON, not source bitmaps at runtime.
- **web**: Three.js/CSG modeling host, texture catalogue and shader adapters.
The common module graph builds independently of role data, character texture aliases and Clay. Character adapters handle legacy specifiers.

- garments: reusable skinned pattern construction and textile parameters.
- neutral-study: transitional object-space surface and swept hair-lock methods.
- qa: correspondence/attribute gate and asset-free regression fixtures.

- **measuring instead of estimating**: `qa/render_views.py` (outline, clay, visible edges, parts and depth of a GLB from exact cameras, CPU only), `qa/panel_check.py` (signed width error and centre shift against drawn panels), `qa/morph_sweep.py` (new crossings through a morph or clip), `fit/guidance_maps.py` (is a normal or depth map usable), `fit/normal_integration.py` (depth from normals, from Q2/e9) and `qa/posed_glb.py` (GLB reader for any pose). `python tools/qa/verify_shared_tools.py` compares them with the archived experiment code. See [which step uses which](../skills/design-to-3d/references/qa-export-tools/measured-steps.md).

- **hand**: parameterized implicit hand surface, wrist edge, mirrored winding and joint weight blending. Each role supplies palm/finger dimensions, bind and rest pose, finish and sheet coordinates.

- **body**: measured torso/arm/leg cross sections, neutral volume, garment rim/settle and blended upper-body skinning; role profiles own anatomical anchors, chest relief and proportions.

- **toon-program**: the original vertex-color material/shadow, paint and skinning pipeline, with typed tint palettes, role-supplied decoration, optional deformation and diagnostic hooks.
- **illustration**: role-independent soft cel fill and post-process pen contour; the role supplies its shadow tint.
- **contact-shade**: the original cloth/skin proximity bake with configurable radius, sampling, smoothing and portable no-Clay host.

- **explicit neutral-study surface**: Manju's real Catmull–Clark quad refinement, open boundaries and explicit position/topology separation, plus fixed anatomical-axis surface projection. Reused without changes by Willow's two genuine eye openings and optical seating. Neither API consumes a role or camera.

- **swept-ribbon**: transported orthogonal sections from paired landmark rails, local curvature and all-section separating extents, nonlocal return limits, shared ring indices and explicit root/tip caps. `sweptRibbonData` exposes real longitudinal quads, cap triangles, exact export indices and section frames while `sweptRibbon` renders the same geometry. The older traced-lock operator is unchanged; curly role assets can migrate explicitly. Independently tested on Willow's actual 23 swept volumes (plus two separately closed cap/curtain solids) and Manju's actual 72 artist-specific swept volumes (plus cap): all individual primitive strict crossings zero after role-guide corrections. Nonfinite/degenerate section inputs are rejected. Ring vertices are geometrically shared at the UV seam, so a texture using the angular coordinate needs a separate split UV export (with geometric seam welded for topology checks).

- **extend-root**: a local indexed swept-ribbon root continuation that preserves all original lateral/terminal vertex positions, directed faces and UV slots, rejecting unsupported mesh attributes instead of silently discarding them. Actual Manju R32 preserved its body/UV/ink/colour data and verified the new root contact. See [kernel constraints](neutral-study/extend-root.md);

- **a head from one film**: `fit/film_head.py` runs the head helpers below in order, from a suitable registered bald-head turn and checked notes to a painted static GLB with an explicit export gate; the [guide](../skills/design-to-3d/references/head-face/head-from-film.md) says what to read off the pictures and how exactly.
- **beginner modeling helpers**: `fit/section_rows.py` (head from rows of three numbers), `fit/outline_surface.py` (a continuous surface with regularized directional curvature), `fit/head_neck.py` (join it to a neck that is read from the same pictures), `fit/face_openings.py` (cut eyes and mouth along drawn lines, with separate eyes and a mouth pocket), `fit/turntable_angles.py` (trusted turn angles from visible tracked marks, with unsupported frames flagged), `fit/paint_views.py` (coherent static pigment from registered views, including one source per eye), `fit/ear_shell.py` and `fit/ear_paint.py` (real ears from three traced loops, joined to the head, and a GLB with one texture), `fit/ears_from_pictures.py` (one selected single-primitive, unrigged head with supported texture/attributes and checked marks), `preview/ruler_crop.py` (read pixel places by eye), `preview/glb_tiles.py` (look at a GLB from many sides at once in Three.js), `neutral-study/hair-layout.mjs` (separate locks in layers), `garments/edge-sheet.mjs` (cloth between two border lines), `rig/bend-correction.mjs` (corrective shape for bends), `drawing/soft-normals.mjs` and `drawing/outline-shell.mjs`. `qa/mesh_report.py` reads an exported GLB back and reports holes, zero-area triangles, folds and self crossings. See the [guide](../skills/design-to-3d/references/research/beginner-modeling-methods.md).
