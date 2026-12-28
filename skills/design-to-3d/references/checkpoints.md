# Modeling checklists and diagnostic stages

Use the stages relevant to your current task. Put cheap, diagnostic gates before expensive finishing: inspect complete static form and separable components, test early skeletal motion if required, then refine appearance, expressions, and secondary motion. Static assets can stop at an appropriate verified stage. During rapid exploration, lightweight visual and metric checks are enough; for milestone reviews or benchmark comparisons, run the full checklist below. Any modeling tool or script stack can be used—the Blender and Three.js helpers below are optional templates.

## 1. Setup and reference hygiene

- Record basic run metadata: reference files used, camera/projection convention, units/axes, pose state, and command/seed so good rounds can be reproduced.
- Keep raw reference inputs separate from derived masks, fits, and renders.
- Register views with a shared scale and crop before comparing candidates. Reserve held-out angle ranges before fitting, keeping mirrored duplicates together in the same split.
- When every observation of a feature was needed to model it, report that the feature has no independent view coverage and aim to add a fresh angle.
- Set feature tolerances before editing, based on annotation repeatability, registration uncertainty, and intended screen size. Define the target gap or thickness range for each interface, along with any intentional contacts.
- Label occluded, cropped and uncertain areas as unknown so the comparison uses genuinely observed background.

## 2. Stage snapshots (recommended milestones)

At each stage, save the visible-edge wireframe, neutral shading, and current material pass from the same cameras.

| Stage | Character focus | Prop / assembly focus | Useful artifacts to inspect |
|---|---|---|---|
| **Block** | Bare head and shared head–neck–body proportions | Major volumes & contact plane | Front/side/3/4 silhouettes, width/depth sections |
| **Semantic cage** | Eye sockets, mouth, ear, jaw loops | Openings, walls, seams, hinges | Visible-edge wireframe, boundary loops, section cuts |
| **Refined form** | Sculpted skin with optical parts toggled | Bevels, shell, insets | Coarse vs. evaluated mesh, signed overlays |
| **Layers** | Flow plan -> main fringe/side/rear pieces -> concealed backing if needed | Interior -> cover -> hardware | Isolated & cumulative views, layer order, clearance |
| **Assembly & articulation** | Isolate semantic parts; confirm neck join, limb joints and basic rig | Moving part sweep | Section cuts, component toggles, short real pose/motion comparison |
| **Appearance** | UV budget, clean base color, quick toon | Material zones and fine markings | Same-camera clay / unlit color / toon; UV and visible texture seams |
| **Expression & dynamics** | Blink, lips, brows, cloth/hair motion | Combined mechanism motion | Intermediate poses, moving attachment and contact tests |
| **Delivery** | Reloaded GLB rig & expressions | Reloaded assembly & pivots | Independent standard viewer check, triangle count, crossing check |

### Optional Blender snapshot helper

If you are authoring in Blender 4.3+ (Cycles + Freestyle), [capture_checkpoint.py](../scripts/capture_checkpoint.py) captures `shaded.png`, `neutral.png` (clay), `wire.png` (visible mesh edges on clay), and `capture.json` (camera/projection matrices and mesh counts) from a baked `.blend` copy:

```sh
blender -b --factory-startup --disable-autoexec "$SNAPSHOT" --python-exit-code 1 \
  --python skills/design-to-3d/scripts/capture_checkpoint.py -- "$OUT"
```

Bake modifiers/pose on a disposable copy first (disable subdivision for the cage pass) and verify `camera_world_rows` and `projection_rows` in `capture.json` match across rounds. Write each capture to a fresh output directory, or pass `--overwrite` to clear and replace an existing one.

**Smoke test**: Give the default Blender cube a colored material, camera, and light. In Edit Mode, select all and subdivide with two cuts, then save a temporary snapshot and run the command above. Expect 56 vertices, 108 edges, and 54 quad faces, with gray clay and a 3 × 3 grid on each visible side. Changing the lens on a second snapshot should change the projection matrix. The helper stops on a live subdivision modifier, or on a reused output path unless `--overwrite` is given.

## 3. Triangle complexity and density

- Distinguish **authoring polygons** (quads/control meshes) from **exported indexed triangles** (including optical layers, hair, and outline shells).
- Count triangles from an independently reloaded GLB. Include optical surfaces, ink/outline shells, and any hidden geometry, and break the total down by head/features, hair, body, clothing, and accessories.
- Check coarse whole-form shape before increasing subdivision density; add loops locally where shape or deformation needs support rather than globally over-subdividing.
- Working engineering guide for full characters: ~10–20k initial faces, refining for quality as needed, then optimizing toward <=60k when quality is preserved. Choose head/hair density from the measured quality–complexity frontier.

## 4. Whole-form visual review

- Review the **bare head** first (cranium/forehead, cheeks/jaw/neck, brow/eye recess, nose–lip–chin profile, ear attachment), then **major flowing hair pieces** (part/crown, broad fringe, side and rear silhouettes, overlaps, scalp coverage), before fine locks, pigment, and ink.
- Show reference above render plus a clean contour/interior-feature overlay (e.g., red = source only, cyan = model only, white = overlap) at normal view size and enlarged crops of the worst regions.
- For hair, review several independently editable broad pieces first: root/mid/tip sections, thin crescent or leaf profile, smooth cubic/centripetal guide, transport and real overlap. Choose a concealed liner only for genuine coverage gaps. A fixed-light clay turntable, contour overlays and separate textured/toon turntable make both flow and shading easy to assess. To diagnose wrinkles, compare curve parameterization, section frame continuity, and actual foldovers against shader/ink strokes.

## 5. Measuring visible differences

Use [base/qa/multiview_diagnostics.py](../../../base/qa/multiview_diagnostics.py) (or an equivalent overlay script) for registered multi-view error boards:

1. **Separate registration from shape**: On a horizontal section (`+x` right), with left/right edge errors `dL` and `dR` (model minus reference), **width error** is `dR - dL` and **center shift** is `(dR + dL) / 2`. Uniform shifts across unrelated parts point to camera registration drift rather than sculpting error.
2. **Signed contour & interior metrics**: Project outer silhouettes and visible interior lines (eye rims, lips, ear, hair gaps), measure signed error along the reference normal (median, P95, worst sample), and check reverse distance to catch spurious protruding geometry.
3. **Unknown regions**: Score only observable pixels; display occluded/cropped regions in gray.
4. **Feature ledger**: Keep a compact record per important feature: intended shape, matched view/pose, current discrepancy, evidence and verdict. A closed silhouette can still have a recessed side eye or a distorted palm. Anchor repeatability and actual visible geometry provide context for each numerical residual; a separate visual judgment complements it. If a detector changes feature identity or a point becomes occluded, re-extract comparable evidence or flag uncertainty.
5. **Focus edits**: Prioritize the one or two largest whole-form discrepancies per round; refine fine local metrics once overall proportions read well.

## 6. Lighting, animation, and export checks

- **Three common-camera diagnostic passes**: Render true clay with independent neutral material, unlit evaluated base color (including any correction masks), and final toon/ink. Inspect clay for folds, holes and normals, color for baked shadows/UV contamination, and final shading for light response. Trace the actual node path: an emission output fed by diffuse lighting remains light-dependent. A simple two-tone preview is usually sufficient during iteration. Sweep the key light around a fixed head/camera and orbit the camera around a fixed head/light.
- **Face-shadow map**: One implementation authors a scalar threshold field in face UVs. Express the surface-to-light vector in the head frame, use the signed horizontal angle to pick a side, and compare its normalized magnitude to the threshold with a narrow smooth transition. Handle overhead light and the center crossing explicitly, and author both sides for asymmetric faces.
- **Attachment and contact under motion**: Define several small consistently identified surface patches along a garment edge, hair root or contact interface; evaluate them on actual posed geometry at rest, intermediate and extreme frames. Preserve the selected vertex/weight bindings and topology signature across the comparison. Weighted-centroid tracking is economical for drift; add distributed distance, orientation and strict intersections to distinguish a gap or edge fold from centroid agreement. Inspect native modifier order, then check exported rest/subdivision/skin or baked motion separately so native viewport success transfers to the delivered asset.
- **Rigging & expressions**: Check inverse bind matrices, joint names and order, valid indices, and finite nonnegative skin weights that sum to 1 within the declared encoding precision. Compare body and garment joints in identical bind, half-bend and full-bend poses; add head turn, eyelid and mouth combinations. For an animated asset, run a short motion sequence early, then assess clothing and hair motion with secondary dynamics off/on at matched frames. A camera orbit assesses static viewpoints; moving the character assesses deformation and inertia.
- **Animated appearance**: If a color patch moves to the wrong body region, trace its coordinate dependency. Prefer a named UV or face-corner mask or a stored rest-position attribute carried through skinning. Translate and rotate the root and bend the actual joints, rather than only moving the camera, to test attachment.
- **Resolved export scope and motion trajectory**: List the actual mesh, armature, material, image and action resources selected for export. Include dependencies deliberately so the source/loaded comparison addresses the same assembly. Sample the full supported trajectory at fixed meaningful poses (including clip endpoints), preserving semantic part and vertex/anchor correspondence through UV seam splits; evaluate normals, actual apertures, contacts and joint motion. Use the [Blender tool compatibility report](../../../references/blender-skills-tooling-review.md) for a measured example in which three requested meshes expanded to ten and only the resolved static scope passed the round trip. Choose tool APIs supported by the actual runtime and verify the structured result and delivered asset.
- **Export verification**: Reload the exported GLB in an independent standard loader (with custom runtime shaders off) to verify axes, units, material slots, UVs, normals, culling side, morphs, and animations.
  - For shape-only edits that should preserve topology/attributes: `python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0`
  - For self-intersection and posed cross-part checks: see [base/qa/triangle-crossings.md](../../../base/qa/triangle-crossings.md).

### Component texturing and UV transfer

Choose each part's representation for the intended appearance and editability. Inventory separately: physical parts, paint/material groups, expression regions and dynamic chains. They can be different partitions of one mesh. For example, isolate skin, iris, fringe, rear hair, garment panels and trim, and toggle occluders to inspect covered surfaces.

- **Allocate before painting.** Estimate texels per world unit and density per island using real surface area and texture resolution. Give close-up features (face, hands, key costume details) useful space across a shared atlas with mip-aware padding. Inspect density range/outliers and checker-pattern stretch; classify deliberate stacked UVs separately from unwanted overlap. Use unique islands for exact projection of differently colored faces, validate source-to-output corner mapping, and compare real held seam close-ups.
- **Three aligned inputs for a targeted paint pass:** existing unlit color, a clean mesh-rendered geometry guide (same orthographic or calibrated perspective view, with silhouette/edges), and the approved design crop. Ask for a local edit that keeps the depicted structure and distinctive patterns aligned. Check the result against the registered guide before transferring pixels. Prefer original color or a stable palette in unseen intervals; label any invented fill.
- **Project only observed color.** For each texel, use its source triangle and barycentric coordinates to locate the surface point. Project it into the registered view and compare its depth with the actual mesh and other occluders. Blend valid samples using an incidence weight such as `confidence × max(0, n·v)^p` (unit normal `n` and direction toward the camera `v`); choose `p` from a matched comparison. Visibility/depth and semantic part identity are separate from facing. Normalize colors across genuinely overlapping trusted observations in a common color space (e.g. bounded per-view gain/bias to an anchor). Leave inconsistent/unknown regions at the accepted prior rather than turning a plausible color fill into observed evidence.
- **Restore UVs without replacing an accepted model.** For texture-only edits, preserve the approved geometry, weights and morphs. Record source transforms, part/face identities, UV sets and material bindings before export. Verify complete one-to-one face correspondence and winding; write UV per face corner so split UV vertices and reindexed output remain correctly mapped. If triangulation changes, make a separate constrained world-space reprojection step with semantic, normal, distance and occlusion checks. Compare uncovered/repeated faces as well as matched ones. In Blender, reacquire the UV layer after mesh/packing operations and check actual exported corner attributes, not only the intervening script's values.
- **Preserve the original look through local edits.** Use a selected 3D surface region projected into UV, then feather a paint mask only near its intended boundary. Verify unchanged pixels outside the mask, matching pattern endpoints across seams, and island-aware padding at mip levels. For smooth missing color, use within-part interpolation or a restrained harmonic fill anchored to good boundary samples. For crisp trim tied to geometry, derive the graphic line from distance to the selected edge; a real raised clasp or button benefits from its own editable geometry. Flat motifs usually remain best in texture. Reload the actual saved/re-exported image and UV binding.

These are implementation patterns; choose a small actual source component and compare against the accepted mesh, colors, and poses before applying a new baker to a full character.

## 7. Character Forge case study — what transfers

[CXP Character Forge, reviewed revision db9f7a2](https://github.com/CXP-2024/cxp-character-forge/tree/db9f7a2318a350a0c8542790fe3af7e338f72b93) documents an author-reported illustration-to-MMD production workflow ([skill entry](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/SKILL.md)). Its [character workflow](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/references/character-workflow.md) motivates early separability and motion checks before costly painting. The [component texturing](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/references/component-texturing.md), [UV transfer](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/references/texture-transfer.md), and [material QA](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/references/texture-refinement-qa.md) describe successful and failed repair attempts. These are independently phrased adaptations to Animake:

| Reusable idea | Practical qualification |
|---|---|
| Whole-character starting mesh and early separation trial | The reported separate-generation pain was mismatched neck sections, proportions, normals and skin tone. Prefer a shared assembly/interface with our editable bare-head and piecewise hair method. A joined generator output is a candidate, not proof of sound topology. |
| Component-specific paint, projected color and UV restore | The [projection script](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/scripts/component_tex/proj_bake.py) actually rasterizes UV points, uses a depth buffer, normal-facing weights and overlap color adjustment. Its last-write UV overlap, broad nearest-fill and asset-specific cutoffs are reasons to check collisions/coverage and use semantic priors in our implementation. [UV restore](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/scripts/component_tex/tb_restore.py) uses centroid matches and a nearest-surface fallback; high match counts alone can miss thin opposite surfaces or missing faces. |
| Early simple toon, expressions, layered dynamics | Match geometry and actual motion first; see the [expression and simulation patterns](topology-and-deformation.md#production-animation-and-material-interfaces) for source-referenced diagnostic and binding ideas. Detailed shading comes after those checks. |

**Optional generator comparison.** The workflow used a Tripo-compatible private proxy, with job submission, recovery and provider-specific parameters documented in its [proxy reference](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/references/proxy-api.md). Treat external generation as a replaceable initializer or benchmark, while Animake's default remains its own editable reconstruction. Prefer one reviewed generation attempt per meaningful change and reconcile uncertain task submissions before retrying. Check the provider's actual model, cost, output rights and privacy; historical proxy options are not official service capabilities. As of 2026-12-27, [official Studio MCP](https://www.tripo3d.ai/blog/tripo-studio-mcp) shares a 200-credit monthly Free Studio allowance; [pricing](https://www.tripo3d.ai/pricing) labels the Free outputs public and noncommercial. [MCP credit rules](https://www.tripo3d.ai/help/mcp/how-do-credits-work-with-tripo-studio-mcp) exclude web trial/retry allowances from MCP. Assess actual entitlements and task charges before using it; no specific P2 access or free production workflow is assumed.

**Provenance.** Character Forge has no repository-level license at the reviewed revision. Its [third-party notices](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/THIRD_PARTY_NOTICES.md) identify a pinned [SucRunBug/tripo-3d dependency](https://github.com/SucRunBug/tripo-3d/tree/2162e925f1ed88e00e66346ba2b534237b710c9c) with no declared license. Its [Charakuru notes](https://github.com/CXP-2024/cxp-character-forge/blob/db9f7a2318a350a0c8542790fe3af7e338f72b93/references/charakuru-methods.md) describe version 1.1.0; [Charakuru's current v2.0 license](https://github.com/nanocle/Charakuru/blob/v2.0.0/LICENSE) is custom source-available, permits scoped private use under its terms, and restricts redistribution, integration, and kit asset extraction. Use these as linked method case studies and develop independent code with Animake's own authorized references. Tripo, Charakuru and Houdini remain optional. This review inspected docs and code, not a replicated production pipeline; our experiments and actual local acceptance checks establish Animake's evidence.

## Map the operation to the repository

Reusable operators live in `base/`; character profiles and inputs stay in `tasks/<role>/`. Paths below are relative to `base/`.

| Operation | Existing starting point | Role / caller responsibility |
|---|---|---|
| Explicit cage | `neutral-study/subdivide-quad.mjs` (Catmull–Clark), `neutral-study/indexed-surface.mjs` | Author semantic faces/boundaries, remap attributes after topology changes |
| Fitting & seating | `fit/head_cage.py`, `model/head-cage.ts`, `neutral-study/projected-anchor.mjs` | Supply calibration, scale, layer filter, and anchors; rebuild sampler after edits. Isolate the intended surface for `projected-anchor`, since outer hits may land on another one, and treat a miss as unknown |
| Eyes & ears | `model/orbital.ts`, `model/fixed-eye.ts`, `model/auricle.ts` | Supply orbital measurements, opening loops, eyelid travel, ear root, pigments. `fixed-eye` `carve` moves positions on a clone; use a topology edit to remove spanning faces |
| Hair locks | `neutral-study/swept-ribbon.mjs`, `neutral-study/traced-lock.mjs`, `fit/mask_row_inverse.py` | Supply Bézier or traced rails, width/thickness profiles, layer order, stable transport, tip treatment and clearance; use a true single apex for pointed locks |
| Volumes & rig | `model/body.ts`, `model/hand.ts`, `rig/humanoid.ts`, `model/weights.ts`, `motion/springs.ts` | Supply profiles, joint positions, rest pose, limits, and spring parameters |
| Cloth & hardware | `garments/pattern.ts`, `model/seams.ts`, `model/rigid-part.ts` | Supply patterns, ease, hems, attachments, and collision checks |
| Finish | `drawing/toon-program.ts`, `model/contact-shade.ts`, `drawing/ribbon-atlas.ts` | Supply palettes, face-shadow map, masks, UVs, and standard-GLB fallback check |


### Blender Agent Studio: transferable review practices

The MIT-licensed [character workflow](https://github.com/ifBars/blender-agent-studio/blob/3f4fc0a26825806beee455b7831ca56b3b70f045/plugins/blender-agent-studio/skills/blender-character-workflow/SKILL.md), [likeness review](https://github.com/ifBars/blender-agent-studio/blob/3f4fc0a26825806beee455b7831ca56b3b70f045/plugins/blender-agent-studio/skills/blender-character-workflow/references/likeness-refinement.md), [attachment inspection](https://github.com/ifBars/blender-agent-studio/blob/3f4fc0a26825806beee455b7831ca56b3b70f045/plugins/blender-agent-studio/skills/blender-asset-validation/scripts/inspect_attachments.py), and [motion inspection](https://github.com/ifBars/blender-agent-studio/blob/3f4fc0a26825806beee455b7831ca56b3b70f045/plugins/blender-agent-studio/skills/blender-asset-validation/scripts/inspect_motion.py) illustrate these practices. Its attachment script tracks weighted centroids on topology-stable evaluated viewport meshes; pair this with actual distributed contact and exported motion checks. The project's [five paired prop-generation reports](https://github.com/ifBars/blender-agent-studio/blob/3f4fc0a26825806beee455b7831ca56b3b70f045/docs/plugin-quality-evidence.md) report five technical-gate passes for the guided workflow and four visual preferences for guided vs one for plain generation, with more reported tokens in every guided run. Use the author-reported skills-only prop comparisons (MCP disabled; three lantern runs, a press and a bridge, with the preview ground hidden in some visual baseline rerenders) as motivation for matched anime-character experiments measuring both quality and resource usage. The source is MIT with [third-party notices](https://github.com/ifBars/blender-agent-studio/blob/3f4fc0a26825806beee455b7831ca56b3b70f045/THIRD_PARTY_NOTICES.md).
