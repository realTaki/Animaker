# Native QA, export and tool adapters

## Routine native static contours

- **Routine native static contours:** Use the [official Three-Live release](https://github.com/google/three-live/releases/tag/v2.0.1) in a persistent CPU Node-engine MCP session. Give it trusted local camera scripts with the selected GLB as an opaque silhouette asset, fixed camera and matching pixel dimensions. Keep the source GLB and its material intact; create the mask variant as a diagnostic copy. The [batch entry](../../../../tools/qa/native-contour-batch.py) renders the camera roster in one session:
  ```sh
  python tools/qa/native-contour-batch.py --asset-dir ./dist/current-assets \
    --width 280 --height 350 --out ./dist/contour-check ./dist/cameras/*-mask.js
  ```
  [Q9/e4](../../../../researches/Q9/e4/experiment.ipynb) gives the actual scene/mask recipe and measured evidence: eight bit-identical cold/warm masks in 0.646 s and native-vs-stock silhouette IoU at least .99765. A subsequent run of the shared batch entry produced all eight original PNG bytes in 1.170 s on PHX. Compare the predicted masks with registered references and continue editing within the same rapid loop. At milestones review ordinary GLTFLoader color/rig output and physical contacts independently; the native renderer's current material/rig behavior differs. Choose a Blender or other standard viewer when it suits the author's toolchain.

- **Bound stock browser lifetime:** Keep the persistent Three-Live MCP path for quick masks. For independent ordinary stock GLTFLoader checks, use a single run-owned browser per validation batch with an explicit isolated context, not a new Chrome profile for each camera or a signed-in/common browser. The [local stock batch helper](../../../../tools/qa/stock_browser.py) uses the installed Chromium and websocket-client, closes contexts and then the browser-level DevTools endpoint even on exceptions, verifies owned PID/start, session/group and isolated-profile evidence, and removes only the run's own scratch in a scoped project-local namespace. Publish validation outputs only after verified teardown. Keep evidence outside the disposable profile; preserve startup stderr and failure receipt if startup fails. If ownership or teardown is unproven, report and retain only that exact run for targeted inspection. The [shared geometry receipt check](../../../../tools/qa/check-geometry-receipt-browser.py) uses this path; [the small lifecycle check](../../../../tools/qa/check-stock-browser-lifecycle.py) verifies success and deliberate failure without model assets. Historical experiment runners remain exact evidence, not new launch templates.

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
| Pictures & measuring | `qa/render_views.py`, `qa/panel_check.py`, `qa/morph_sweep.py`, `qa/posed_glb.py`, `fit/guidance_maps.py`, `fit/normal_integration.py` | Supply the GLB, panel boxes, morph or clip names, part labels; see [steps a tool measures](measured-steps.md) |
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
- Every measuring command by step: [steps a tool measures](measured-steps.md)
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

**Verify native rig export at the intended pose.** At a neutral rest frame compare evaluated parent transforms (including non-unit anatomical scale), skin binds, per-semantic part rest correspondence, actual face-corner attributes, morph deltas and exact clip channel target/path bindings. Follow corresponding world trajectories through intermediate poses; verify source-time and loop boundaries. [Q9/e5](../../../../researches/Q9/e5/experiment.ipynb) found both Blender 4.3.2 compatibility and current 5.2.6 pristine exports lose the tested Pilot anatomical Head scale (1.12→1.00), despite retaining all four images and 30 clip names. Native scene editing remains viable independently ([Q9/e8](../../../../researches/Q9/e8/experiment.ipynb)); choose native output plus a separately verified interchange contract and repair the specific transform/attribute binding before adopting a replacement exporter.

For known native strict-positive contacts, use the optional [crossing witness visibility diagnostic](../../../../base/qa/crossing_witness_visibility.md) to recover a true segment and report exposed, continuously covered and unknown under the supplied actual opaque orthographic camera policy. Reuse the strict ledger, actual posed geometry and real face-owner IDs. [Historical Willow](../../../../tasks/willow/studies/hair-contact-visibility/experiment.ipynb) includes96 actual independent direct-ray/interval probes; do not infer physical clearance from fixed-view occlusion or map face IDs across topology changes. Report actual exposed local defects together with physical topology, all original pair counts and unknowns.


### Separate native motion from diagnostic visibility

After animation/morph and world/skeleton updates, verify current actual skinned bounds rather than interpret missing rendered parts as mesh defects. Use no-cull as a correctness baseline or recompute exact bounds; for large repeated cropped scenes a conservative per-joint influenced AABB can reduce CPU updates under an explicit affine, finite, nonnegative four-slot weight and immutable cache contract, with exact fallback on active morph and invalidation after source edits. [Q9/e4 native animated continuation](../../../../researches/Q9/e4/animated-bounds-followup/outcome.md) finds C/D14/14 exact pixels/positions vs no-cull, all vertices enclosed, Willow cached stock7/10 missing43,892 pixels. Exact bounds58.35→1.70ms, no-cull total16.4→D13.4ms; no meaningful Pilot overall benefit. Prefer the simplest verified policy for the actual source. This is viewer correctness/cost, not model geometry, shader or art validation. The [optional shared animated skin bounds API](../../../../base/preview/animated-skin-bounds.md) now has stricter malformed-input guards and 14-case actual replay with all56 original RGBA/world digests exact; call explicitly, no viewport default changes.


### Consider lossless native binding storage independently of mesh LOD

When many native glTF primitives duplicate the same ordered global joints/root/IBM domain, qualify each used positive influence and standard accessor reference before grouping smaller palettes, preserving exact weight bytes and every active global joint/inverse bind, valid zero slots and non-skin payloads. [Q9/e33](../../../../researches/Q9/e33/experiment.ipynb) on actual Willow/Pilot retains all14 posed F32/RGBA exactly, Willow skin215→2 and Pilot7→1, file−16.97%/−.304%, matrix capacity down (not total runtime memory); scoped7/7. Unchanged V/I over-limit still makes the official full strict validator invalid. This is a loading/serialization option under narrow standard skin schema, not geometry simplification, altered validator limits, or default exporter activation. The [optional guarded offline repacker](../../../../base/qa/native-skin-palette.md) can be called explicitly on the qualified source schema, creates a separate output, and reproduces both native B bytes and all14 original pose/pixel comparisons. Use verified native input ownership and the unchanged strict validator.


### Exact native sparse morph payload storage

When an eligible original dedicated dense Float32 morph accessor contains many true zeros, compare exact sparse storage with unchanged target IDs and native semantic metadata; keep every row containing any nonzero raw IEEE bit including signed zero, use correct all-zero implicit representation and preserve all other original view bytes. [Q9/e41](../../../../researches/Q9/e41/experiment.ipynb) on actual Pilot/Willow passes6/6 both: selected payload −92.71%/−83.78%, whole file −.863%/−5.76%, actual all native arrays and92 ordinary/normal RGBA records exactly unchanged. Stock loader still allocates the same decoded dense morph bytes. Qualify schema/references and exact native motion/render after explicit repack; this is a compact storage option, not simplification/runtime GPU or default exporter activation. The [optional exact sparse morph API](../../../../base/qa/native-sparse-morph.md) has a separate narrow output reader; fresh replay reproduced both B bytes, all 23 native CPU pose states and 92 paired stock records. Keep actual dense decoded storage distinct from file-byte savings.


### Use the minimum exact native index storage width

Before considering topology reduction, inspect the actual decoded native scalar indices and dedicated accessor/view ownership. In a qualified standard GLB, a UInt32 stream whose actual values all fit UInt16 without the maximum reserved sentinel may be narrowed with the same ordered I and all other view bytes preserved. [Q9/e51](../../../../researches/Q9/e51/experiment.ipynb) on actual Pilot/Willow narrows7 dedicated streams, 7/7 scoped, actual whole-file −7.122%/−.631% and actual selected loaded index bytes exactly halved. All14 paired same-camera native world/RGBA and original strict validator diagnostics exact, both still invalid from existing unrelated quotas. This is lossless storage, not mesh LOD, total GPU memory, speed or default exporter activation. Recheck actual shared/alias/unknown references and exact native custody. The [optional exact index width API](../../../../base/qa/native-index-width.md) qualifies dedicated input streams, rechecks every unchanged view and numeric index, and reproduces both original native B bytes, all 14 CPU poses and 28 ordinary captures with the same strict diagnostics. Invoke on a separate qualified original; no default exporter change.


### Reversible stock draw batching is independent of authoring topology

Consider temporary preview batches only within actual compatible opaque material, texture, parent/local/world transform, skeleton/bind and attribute domains; retain independently editable source owners and joint/morph/animation ownership. Store original range offsets and restoration information; compare full native world P/I/attributes, ordinary stock pixels, source restoration and actual memory/draw counts. [Q9/e53](../../../../researches/Q9/e53/experiment.ipynb) actual Willow 184 owners/24 groups, 215→55 calls (−74.42%), same326632T, all8 actual native pairs exact and original restored. Additional retained CPU typed arrays7.934664MB (~69% more); Pilot source no eligible group. Local SwiftShader timing is descriptive; keep separate shaders, picking, transparency, active per-owner animation and deployment-specific qualification. No automatic default or authoring merge.


### Prioritize by actual geometry only when a hard strict-check budget justifies it

In an original fixed native pose/owner contact domain, use a conservative broadphase and exact strict checks on all feasible pairs when affordable. [Q9/e58](../../../../researches/Q9/e58/experiment.ipynb) actual CC0 source six blocks same4096 selected checks, point-to-triangle vs vertex distance rank boosts macro recall28.97→53.50% but misses7081 strict occurrences; actual full exhaustive CPU5.576s versus B5.610s including shared broadphase. Use point-to-face ranking only as an exploratory hard-budget priority, never as a physical exclusion certificate or substitute for exact contact checking.

### Distinguish normalized weight quantization from lossless native storage

Keep original F32 authoritative source. When generating an explicit runtime copy under the qualified standard native schema, choose an integer simplex preserving exact positive joint support and row sum, then compare actual original/native consumer P/N, original material/UV and exact source-relative contacts/degenerate faces in held motion. [Q9/e61](../../../../researches/Q9/e61/experiment.ipynb) real independently authored Siroino PC/Mobile U8/U16 each7/7 scoped, peak world .269633/.000981mm and normal .158857/.000699°, no new sampled proper pair or degenerate IDs. U8/U16 weight stream75/50% savings but whole file only1.478/.985% PC and .683/.455% Mobile. U16 is a lower-risk first option in similarly qualified native consumers; consider U8 only with explicit local evidence. These are lossy W values (tiny positive slots retained and inflated), neither exact geometry guarantee, general GPU performance claim nor automatic exporter default. The [optional guarded native weight precision API](../../../../base/qa/native-weight-precision.md) requires an explicit U8 or U16 choice and the qualified dedicated standard source schema, preserves original F32 custody and all non-W view/accessor metadata and bytes, and reproduces all four original full candidate output bytes, 42 actual native source and candidate stock/direct contexts, and original source-relative contacts. Keep this optional and verify real posed source acceptance.


### Accelerate the same exact predicate; keep adjacency policy independent

A conservative triangle broadphase can use deterministic radius classes and actual per-class maximum radius while preserving the original final bound/AABB tests, adjacency predicate and sorted original pair IDs. [Q9/e64](../../../../researches/Q9/e64/experiment.ipynb) actual Willow native three poses and real CC0 GirlA rest, all371627 conservative/11175 strict occurrences exact; measured CPU22.742→7.692s. Genuine new strict identity denominator was absent, strict5/6 qualification remains rejected. This is a workload-specific exact raw-index acceleration mechanism, not a geometry edit, sampled/approximate exclusion, continuous contact or default; validate actual pair arrays including meaningful novel source states.

Separately, record whether an exact predicate excludes shared **raw** indexed vertices or source-validated physical lineage. [Q9/e65](../../../../researches/Q9/e65/experiment.ipynb) on actual native Siroino checks all12110 additional excluded candidates; one genuine development strict crossing in a pair sharing only one physical vertex is .506757mm from that vertex. Four fresh native subframes retain85/85 strict occurrences and9 novel source IDs. All5 integrity gates pass, not proof adjacency exclusion is safe. Preserve original source face identity and explicitly audit adjacent interior-penetration witnesses rather than treating welding/exclusion as collision repair. Actual physical crossing definitions do not cover continuous/tangent/coplanar contact.


### Use exact source contact acceleration only where workload benefits

The follow-up [Q9/e67](../../../../researches/Q9/e67/experiment.ipynb) tests unchanged e64 five radius classes on actual independently authored Siroino PC/Mobile, eight fixed native real states; true novel source IDs20/17, all83,384 conservative and245 strict arrays exact vs original,32 measured calls and separate parity audit. CPU aggregate11.93699→9.52365s (−20.217%, narrow threshold pass), PC faster23.54%, Mobile +.49% slower. Use optional measured acceleration on genuinely heterogeneous workloads, same exact original final pair predicate and adjacency policy, retain recheck of novel contacts; no generic speed or universal default. e64's missing-novel qualification verdict remains unchanged. The [optional guarded Float64/raw-index radius-bucket helper](../../../../base/qa/radius-bucket-contacts.md) now reproduces all twelve original actual native blocks (455,011 conservative and 11,420 strict occurrences), including the original source-specific novelty identities; it leaves the existing raw strict predicate and defaults unchanged. Consider it for a measured suitable workload, preserving the separate physical-lineage audit and the original e64/e67 timing evidence.

### Preserve native skin identity when only deduplicating storage payloads

If an actual qualified native GLB must retain original separate skins/accessors and local JOINTS/W, compare exact entire inverse-bind payload bytes and source domains, share only identical binary storage while retaining original accessor IDs and metadata, and verify actual original native posed P/I, runtime bone/IBM rows and ordinary RGBA. [Q9/e68](../../../../researches/Q9/e68/experiment.ipynb) actual Willow215/Pilot7 skins retained, full-file−15.570193%/−.265794%; all14 exact direct native poses/28 ordinary captures and original strict invalid diagnostic status unchanged. Actual runtime matrix capacities unchanged. Preserve original editable source; shared storage is an alias, so future raw mutations require copy-on-write, not assuming independent physical payloads per original ID. No default, new rig or runtime memory claim. The [optional guarded IBM payload deduplication API](../../../../base/qa/native-ibm-dedup.md) constructs a separate same-domain native copy, proves every original accessor/view raw payload and only the exact expected alias, and reproduces both B bytes plus actual14 direct/28 stock captures and all original ordered bone/IBM associations.


### Qualify actual temporal contact support before a swept proxy

Use genuine native intermediate states and fixed endpoint intervals to qualify a diagnostic against original face identities. [Q9/e71](../../../../researches/Q9/e71/experiment.ipynb) actual CC0 Siroino finger native source, six development intervals/53 states, finds zero intermediate-only strict IDs. The earlier [Q9/e44](../../../../researches/Q9/e44/experiment.ipynb) odd-only actual witness remains valid; the new right endpoint covers it. Source qualification STOP (1/3), no proxy built or held verdict. Seek real endpoint-novel witnesses and account for nonlinear skinning before comparing any linear swept proxy. Finite sampled absence is not continuous clearance.

### Distinguish simulated cache locality from exact raster equivalence

On original qualified opaque exclusive triangle streams, preserve each original oriented face tuple, index lineage inverse map, full native world/attribute/rig payload and actual same-camera consumer pixels when comparing an alternate ordering. [Q9/e74](../../../../researches/Q9/e74/experiment.ipynb) actual Pilot/Willow and CC0 PC/Mobile, all20 native world/strict inputs exact, LRU16 miss reductions29.73/19.25/70.72/68.22%. Willow misses the20% gate and 25 pixels differ across11/20 pairs despite exact world shape. Use actual stock raster comparison as independent evidence, not a consequence assumed from geometry equality; cache simulation is not measured GPU speed. Same-file-size ordering only, strict5/7 reject; preserve original ordering by default.


### Evaluate expression-active source regions and adjacent contact after head LOD

When simplifying a source head with actual expression morph support, protect all true aperture/rim interfaces and compare real expression-active source area, full/active held errors, source face lineage and originally adjacent neck/clothing contacts. [Q9/e76](../../../../researches/Q9/e76/experiment.ipynb) untextured Willow original24384→18000T, exact four rims and protected original faces, true held active RMS.019493→.015362mm but absolute gain below.05mm, unsupported new proper occurrences20 both and unresolved possible inherited6454→6674. Initial unused-UV qualification STOP and narrow untextured-source requalification preserved. Local appearance and locked rim exactness do not certify changed neighboring facets or textured UV quality. Both absolute4/5 reject; expression-aware sampling is an option requiring actual meaningful benefit and physical acceptance.

### Preserve source-native function identity and test the real output

For a source-known articulated task, use its measured anatomy and explicit
reachable target trajectory to transport the intended movement. Verify actual
target body, clothing and facet/contact evidence separately. [Q9/e81](../../../../researches/Q9/e81/experiment.ipynb)
improved the engineered wrist task from 18.416 to .005601 mm with analytic
reach, yet remained a strict physical reject (A3/6, B4/6, B1/2). Do not infer
target authored motion or general safe contact from the task-space gain.

When original native sparse index/position/normal payloads are exactly
identical, consider shared serialized storage with independent semantic
controls and copy-on-write edit custody. [Q9/e82](../../../../researches/Q9/e82/experiment.ipynb)
retained 717 independently named native functions and actual source poses
exactly, scoped 8/8 on both CC0 sources, with diagnostic serialized bank
savings 11.21% / 7.44%. Treat this as source-known payload identity, not a
general exporter/runtime or model simplification. For compound source
functions, inspect actual overlap: where two known unilateral contributions
are byte-identical on the same support, evaluate applying the shared value once
against a genuine independent combined author target. [Q9/e84](../../../../researches/Q9/e84/experiment.ipynb)
passed the two matched native garment cases (baseline 0/2, equal-once 2/2; B8/8
relative), shared RMS 6.764→0 mm, and identical inherited contacts. Preserve
separate isolated and assembled visibility evidence; this is not a universal
union rule.

### Qualify the observable geometry and preserve sampled identities

For a solid-containment check, establish actual positive inside support in
strict-zero crossing cases as well as outside controls. [Q9/e83](../../../../researches/Q9/e83/experiment.ipynb)
qualified 25 genuine closed source components and 29 eligible pair-state rows
across four source-only dev states. The 384 strict-zero reference points were
all outside, while already-crossing pairs included 73 confidently inside
points. Source qualification stopped (3/4); no containment comparison or held
candidate was attempted.

Actual motion tracks from a source-known rigid material region help locate a
functional hinge line. Check direction separately from perpendicular location
and distal point prediction, and retain the axial gauge ambiguity.
[Q9/e85](../../../../researches/Q9/e85/experiment.ipynb) had B absolute 5/5 and
relative 2/3 strict reject: line distance 16.821→.0453 mm, held distal RMS
11.826→.8928 mm, but angular error .297→.970° worsened. The material membership
was known, not automatically inferred.

Use the original exact contact predicate for sampled motion. Where both
original faces are unchanged, an exact incremental computation can reuse prior
decisions; recompute all changed-face incidences and compare the actual pair
and degenerate identities against the full same-state reference.
[Q9/e87](../../../../researches/Q9/e87/experiment.ipynb) reproduced 25/25 actual
sampled state identities and six canonical witnesses, including 4,982 gained
and 4,982 lost occurrences in Sick; recorded matched algorithm totals 79.74→19.49 seconds (excluding decode/report).
This is exact sampled-state reuse, not a swept or continuous contact guarantee.

For an explicitly disjoint set of source-native animation channels with
compatible clocks and loop endpoints, verify a standard precomposed clip
against separate runtime layers on the actual body and clothing.
[Q9/e88](../../../../researches/Q9/e88/experiment.ipynb) passed 5/5 scoped
portability gates; additional 28,004 bytes, independent CPU A/B maximum
.00009613 mm and direct stock A/B maximum .00011290 mm, identical 269,488
sampled proper pair occurrences. This measured body/clothing subset is
distinct from full-role author motion or arbitrary layered blends.

### Choose compact representations and local shape by independent fidelity

Retain the authoritative source F32 UV values. For a qualified active textured
native copy, test normalized precision with the actual texture transforms,
visible-owner color and mapped normals, alongside exact source UV
nondegeneracy and orientation. [Q9/e86](../../../../researches/Q9/e86/experiment.ipynb)
passed U16 7/7 while U8 3/7 rejected with 12,456 new source-nondegenerate
collapses and 30 reversals; both used a four-byte vertex stride. Keep the
optional lower precision explicit and source-specific.

A compact function basis should retain the local intended response and
inactive control isolation, rather than optimizing normalized shape error
alone. [Q9/e89](../../../../researches/Q9/e89/experiment.ipynb) CC0 native
rank10 weighted representation reduced macro normalized active error by 11.1% but increased
inactive leakage 5.16→8.17 mm, novel contacts 25→26, and only saved about
5.21/5.59% whole-file-plus-map. Both variants 3/7, relative B2/4 strict reject;
preserve original editable controls.

For local neck profile reconstruction, measure actual registered source
support and compare the held native surface and the real mesh boundary
separately. [Q9/e90](../../../../researches/Q9/e90/experiment.ipynb) same
front/profile station measurements, two-axis versus radial local ellipse
gave both absolute 1/2 and relative B7/8 reject; mean .496→.532 mm and actual
Slim boundary 23.92/24.78° fail despite analytic C1 and no new strict contacts.
Prefer source-verified local boundaries over assuming an analytic smooth
function alone guarantees a seamless whole body.

### Compare local geometry with matched physical lineage

When tessellation changes, supplement raw strict triangle-pair totals with the
original physical/source parent correspondence where it is genuinely known.
In [Q9/e92](../../../../researches/Q9/e92/experiment.ipynb), exact planar midpoint
subdivision of selected actual positive hair-contact cases raised raw counts
by 43.5–49.7% while preserving every sampled original parent label and
strict/inclusive parent-interval coverage and length. Prefer same-topology
comparisons or explicitly retain the parent denominator in such a qualified
diagnostic; parent interval sums are not global unique contact length, contact
severity, or a substitute for independent true native pose and surface checks.

For local body profiles, treat sparse visible supports as observations of
particular controls rather than authoritative whole surfaces. The real native
hand and forefoot comparisons
([Q9/e93](../../../../researches/Q9/e93/experiment.ipynb),
[Q9/e96](../../../../researches/Q9/e96/experiment.ipynb)) show that extra local
digit/station controls can improve measured support without necessarily
passing true source surfaces, held masks, contact, or boundary-angle gates.
Use the known neutral chart and preserve measured and unmodeled axes
explicitly; add independent section/depth evidence and check geometric
transition facets rather than relying on an analytic smooth fade alone.
Similarly, sparse biharmonic initialization and a bounded nonelliptic calf
profile improved local same-index error in
[Q9/e95](../../../../researches/Q9/e95/experiment.ipynb) and
[Q9/e97](../../../../researches/Q9/e97/experiment.ipynb), but neither met
absolute native geometry/visibility/seam criteria. Use these only as trial
initializers for qualified known charts. Distinguish omitted-but-visible
coordinates from genuinely occluded points:
[Q9/e94](../../../../researches/Q9/e94/experiment.ipynb) stopped because all
742 actual interior vertices were visible under the locked source views.

### Profile an actual inverse before choosing a source cache

When a bounded inverse repeatedly evaluates the same native source decoder
and viewpoints, measure the actual forward cost and frozen source eligibility
separately from a learned-versus-procedural fit. In
[Q8/e1](../../../../researches/Q8/e1/experiment.ipynb), one actual source
observation improved the four-control source rank, but the released pure-A
development calibration reached its 200 s operational cap before B or held
evaluation. A separate static-first-hit source cache preserved exact depth,
face/owner and features across 41 real source states and both traversal
orders; median source forward .232→.0386 s, total41 including cache build
10.06→2.11 s, formally 5/6 STOP because no real equal-depth replacement
opportunity occurred. Seven subsequently locked actual source anchors
exercised the tie branch with all fourteen raw-buffer comparisons exact
(6/6 source-only). Preserve both outcomes: qualify immutable projected
coordinates, original face ordering/tie and complete buffer parity, measure
cold and warm effort, then independently check the intended candidate and
held evaluation before adopting an inverse method. A separately released optimized pure-A continuation then actually completed all20 development rows in39.268 s (854 forward trials, max58≤81), resolving the prior operational cap. The original native geometry guard still failed for Joy (mean moved RMS1.125125 mm>1); the source Joy .9 estimate introduced ClosedSmile .297719 even though the known source feature self-loss was zero. Use this as a reason to inspect coupled finite-search behavior rather than declare a learned-method benefit or a generally unidentifiable observation. This is source-specific
cache evidence, not an A/B accuracy or runtime guarantee, and no default
scientific route changed. No B fit, held evaluation or final role candidate was obtained.
