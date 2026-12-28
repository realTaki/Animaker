# Native QA, export and tool adapters

## Routine native static contours

- **Routine native static contours:** Use the [official Three-Live release](https://github.com/google/three-live/releases/tag/v2.0.1) in a persistent CPU Node-engine MCP session. Give it trusted local camera scripts with the selected GLB as an opaque silhouette asset, fixed camera and matching pixel dimensions. Keep the source GLB and its material intact; create the mask variant as a diagnostic copy. The [batch entry](../../../../tools/qa/native-contour-batch.py) renders the camera roster in one session:
  ```sh
  python tools/qa/native-contour-batch.py --asset-dir ./dist/current-assets \
    --width 280 --height 350 --out ./dist/contour-check ./dist/cameras/*-mask.js
  ```
  [Q9/e4](../../../../researches/Q9/e4/experiment.ipynb) gives the actual scene/mask recipe and measured evidence: eight bit-identical cold/warm masks in 0.646 s and native-vs-stock silhouette IoU at least .99765. A subsequent run of the shared batch entry produced all eight original PNG bytes in 1.170 s on PHX. Compare the predicted masks with registered references and continue editing within the same rapid loop. At milestones review ordinary GLTFLoader color/rig output and physical contacts independently; the native renderer's current material/rig behavior differs. Choose a Blender or other standard viewer when it suits the author's toolchain.

## Resolved export scope and motion

- **Resolved export scope and motion trajectory**: List the actual mesh, armature, material, image and action resources selected for export. Include dependencies deliberately so the source/loaded comparison addresses the same assembly. Sample the full supported trajectory at fixed meaningful poses (including clip endpoints), preserving semantic part and vertex/anchor correspondence through UV seam splits; evaluate normals, actual apertures, contacts and joint motion. Use the [Blender tool compatibility report](../../../../references/blender-skills-tooling-review.md) for a measured example in which three requested meshes expanded to ten and only the resolved static scope passed the round trip. Choose tool APIs supported by the actual runtime and verify the structured result and delivered asset.
- **Export verification**: Reload the exported GLB in an independent standard loader (with custom runtime shaders off) to verify axes, units, material slots, UVs, normals, culling side, morphs, and animations.
  - For shape-only edits that should preserve topology/attributes: `python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0`
  - For self-intersection and posed cross-part checks: see [base/qa/triangle-crossings.md](../../../../base/qa/triangle-crossings.md).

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

## Versioned optional geometry tools

The lightweight route pins Three.js 0.179.1. Its [NURBSSurface](https://github.com/mrdoob/three.js/blob/r179/examples/jsm/curves/NURBSSurface.js) supplies weighted tensor-product surface evaluation, useful for smooth independently controlled patches; author tessellation, semantic boundaries and export checks around it. Newer upstream development ([snapshot](https://github.com/mrdoob/three.js/tree/9f75186752b0f456519e854f49f326e368bfa956)) contains [LoftGeometry](https://github.com/mrdoob/three.js/blob/9f75186752b0f456519e854f49f326e368bfa956/examples/jsm/geometries/LoftGeometry.js) for aligned ordered sections with open/closed and end-cap options, [PersonGenerator](https://github.com/mrdoob/three.js/blob/9f75186752b0f456519e854f49f326e368bfa956/examples/jsm/generators/city/PersonGenerator.js) for low-poly instanced city people with repeatable part/pose variation, and [Sculptor](https://github.com/mrdoob/three.js/blob/9f75186752b0f456519e854f49f326e368bfa956/examples/jsm/misc/Sculptor.js) for brush-based dynamic subdivision/decimation. These newer helpers are absent from r179. Lofting can save routine section connectivity work while we retain feature-specific topology; the crowd generator illustrates small archetype families, a useful starting point for studying shared controls before detailed anime-face authoring. Sculpt an unrigged disposable proxy before establishing stable semantic IDs, weights and morphs. Evaluate alternative tools on the same actual asset and edit tasks before changing the default dependency or backend.

[Q9/e1](../../../../researches/Q9/e1/experiment.ipynb) compared the fixed r179 sweep, r179 NURBS and the released [r185 LoftGeometry](https://github.com/mrdoob/three.js/blob/r185/examples/jsm/geometries/LoftGeometry.js) on three existing Willow locks at matched controls and rest/edit states. NURBS reduced sampled longitudinal turn but introduced self-intersections in one actual lock; use controlled fairing with explicit root/tip boundaries, preserved volume, local edit and contact checks. Loft preserved corresponding ordered side-ring positions and source contour error, while its triangulation and longitudinal UV convention changed geometry/contact and station bindings. For assembling already-good sections, match diagonals, caps, welded topology, local UV and pigment/rig anchors to the required editable contract. The current sweep is the practical baseline for these particular locks; evaluate newer alternatives when the intended edit or surface representation benefits from them.

## Shared repository operators & QA

Put reusable geometry, fitting, drawing, and rig operators in `base/`, and keep character-specific calibration, profiles, and inputs in `tasks/<role>/`. See the [operator map](#map-the-operation-to-the-repository) before duplicating existing utilities.

Useful repo checks:
- Core unit & decoupling suite: `npm test`
- Shape-only topology/attribute preservation check:
  ```sh
  python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0
  ```
- Self-intersection / cross-part crossing check: `python base/qa/strict_crossing_gate.py model.glb --node "mesh name" --check`
- Quick two-image contour overlay (no manifest): `python base/qa/sheet_overlay.py sheet.png render.png out.png --box x0,y0,x1,y1`
- Registered multiview error board: `python base/qa/multiview_diagnostics.py manifest.json out_dir [--overwrite]`

## Optional Blender editing route

For repeated native Blender edits, explore its [official MCP server](https://www.blender.org/lab/mcp-server/) and [implementation](https://projects.blender.org/lab/blender_mcp/src/branch/main/readme.md): a persistent Blender process can retain the editable scene between requests. Verify the supported Blender version and [official background command](https://projects.blender.org/lab/blender_mcp/src/branch/main/addon/blender_mcp_addon/__init__.py) (`blender --background file.blend --command blender_mcp`) and synchronous execution route in your environment. A regular prebuilt Blender binary can run in background without a display; the separately compiled [headless build option](https://developer.blender.org/docs/handbook/building_blender/options/) or [Python bpy module](https://docs.blender.org/api/main/info_advanced_blender_as_bpy.html) merits its own footprint/compatibility check. Use the same scene checkpoints and native pose/export tests as the CLI route; a scripted batch is a useful alternative for known operations. [Q9/e8](../../../../researches/Q9/e8/experiment.ipynb) measured six actual Pilot edits in Blender 5.2.6: all twelve final native scenes agree exactly in the expected edit arrays, unchanged resources and evaluated geometry. Prefer one scripted batch for a known sequence (2.014 s); use the official persistent MCP for interactive local changes (warm 12.52 ms; corrected whole session 2.745 s vs six separate CLI starts 10.379 s). Save and verify the checkpoint before using the official upstream integration test’s terminate/wait lifecycle. The original SIGINT shutdown timed out on this host (17.62 s total); retain the measured distinction. Native scene fidelity and final GLB export checks are separate. Three.js + Three-Live remains the measured lightweight static projection route under [Q9/e4](../../../../researches/Q9/e4/experiment.ipynb).

Choose one verified local executable through ANIMAKE_BLENDER or ANIMAKE_THREE_LIVE. The [actual toolchain manifest and read-only probe](../../../../tools/toolchain/version-matrix.md) show installed/current versions, historical pins and measured compatibility. The contour adapter checks official asset-resolution metadata before accepting images; verify the intended assets and camera when a contour is missing.
