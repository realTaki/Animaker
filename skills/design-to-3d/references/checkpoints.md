# Reproduce and judge a modeling round

Choose stages relevant to the request. A repair can start at a failing row if earlier evidence is still valid. For a modeling process study, keep the [timecoded observations](cube-to-sorin.md) separate from evidence produced on the target model.

## Freeze the experiment

- Record source IDs and hashes, frame index and presentation time, accepted interpretation, units, object transform, pose and layer state. Keep private media and generated artifacts outside Git. Save actual commands, dependencies, seed, source revision, parameter hash, topology version, binding map, camera matrices, pixel dimensions/aspect, render settings, color management, lights and output hashes. Preserve inputs needed to rebuild each **intermediate** object. A final surface decimated later loses that history.
- Fit common cameras with landmarks that survive the layer changes. Freeze the registered crop and transforms for each view. Keep corresponding views from all layers and adjacent or mirrored duplicates in the same split. With eight stills, for example, reserve a rear three-quarter and obtain extra adjacent guards if needed. Use separate fitting views of the relevant features. If all observations of a feature were needed to build it, report no independent coverage and acquire a fresh angle where possible.
- Set feature tolerances before editing using annotation repeatability, registration uncertainty and intended screen size. Define the allowed gap or thickness range for each interface and any intentional contacts. Mark occluded, unresolved and out-of-frame regions separately. Extra repeat renders of the same source cannot resolve ambiguous geometry.

## Save matched stages

Use a stable key such as `asset/revision/stage/layer/pose/view/pass`. At **each** applicable stage save the actual visible-edge wire, neutral shaded surface, and current material pass on the same cameras. Include a coarse turn and close sections. Identify temporary materials. Mark any unavailable pass and its reason. Add part IDs, depth, features, overlays, and the reference-over-render plate for comparison. Use fitting views until the blind audit.

| Snapshot | Character | Other asset | Evidence to keep |
|---|---|---|---|
| Block | Bare head and body separately | Major volumes and contact plane | Width, height and depth sections, negative spaces and pivots |
| Semantic cage | Bare sockets, mouth, ear, branch points and joint rows | Open channel, wall, seams and hinge | Untriangulated source edges if authored as quads, face adjacency, boundaries, section cuts |
| Refined form | Sculpted skin with optical components toggled | Evaluated bevels, shell and inset | Coarse and evaluated meshes, rule and level, correspondence, shrinkage and residual changes per round |
| Layers | Cap → inner → outer groups, base wear → outer → hardware | Interior → cover → hardware | Isolated and cumulative views, depth order, root and end sections, minimum clearance |
| Appearance and motion | Facial keys, joint sweep, contact poses | Surface finish, moving part sweep where applicable | Neutral, material and ink controls, fixed-view light test, fixed-light turn, motion and return |
| Delivery | Reloaded rig and expressions | Reloaded assembly and pivots | Exact export hash, independent loader/version, held-out overlays, motion limits and runtime differences |

### Optional capture for a baked Blender snapshot

For Blender 4.3 with Cycles and Freestyle, [capture_checkpoint.py](../scripts/capture_checkpoint.py) captures **one** stage, layer, pose and registered camera per invocation. Use a trusted, packed, single-view-layer `.blend` with lights and a full-frame perspective or orthographic camera. On a disposable copy freeze the pose, realize instances, convert surfaces to mesh and bake modifiers and shape keys. For the cage copy disable subdivision first. Keep source edge IDs and avoid triangulation until the export check. Exclude unrelated geometry. Use opaque mesh controls without displacement, drivers, motion blur or compositor effects. The script changes only the loaded session, writes to a **new** output directory and never saves the scene.

Run from the repository root with `SNAPSHOT` and `OUT` set to absolute paths outside the repository.

```sh
blender -b --factory-startup --disable-autoexec "$SNAPSHOT" --python-exit-code 1 \
  --python skills/design-to-3d/scripts/capture_checkpoint.py -- "$OUT"
```

Open `shaded.png` (scene materials), `neutral.png` (clay override) and `wire.png` (visible marked mesh edges on clay). Check for empty or clipped passes. Compare `camera_world_rows`, `projection_rows`, resolution and pixel aspect in `capture.json` before comparing pixels. Also verify the same object registration and pose. The report binds snapshot and script hashes to output hashes and source mesh counts. Include any external dependencies in the run record. Dense lines may merge at display size. Inspect enlarged crops or a separate registered close-up. This diagnostic omits hidden edges, semantic IDs, overlays and custom runtime drawing. In other tools use the host's true face edges and depth test, keeping evaluated triangles distinct from the authoring cage.

**Smoke test without a role.** Use the default Blender cube with a colored material, camera and light. In Edit Mode select all and subdivide with two cuts. Save a temporary snapshot and run the command above. Expect 56 vertices, 108 edges, 54 quad faces, gray clay and a 3 × 3 grid on each visible side without diagonals. A lens change on a second snapshot should change the projection matrix. A live subdivision modifier or a reused output path should stop the helper.

## Measure the visible differences

1. Render the baseline and candidate separately. For **each**, superpose the same registered reference paths on the actual geometry projection. Use cyan for source only, magenta for model only, white for overlap. Keep original-size masks for scoring. Label object, revision, pose, view, angle uncertainty, scale and pass. Include a second plate with original above and render below.
2. Extract the outer boundary from the foreground mask. Extract visible inner paths from named edges tested against depth or transitions in semantic IDs. A crease inside one ID needs a tagged edge or separate mask. Match like features only, splitting at corners, crossings and occlusions. Keep geometry, ink and cast shadows separate. Flag missing expected features and extra visible surfaces. Never silently drop them from a mean.
3. For a reference sample `p` choose the matching projected point `q` along a declared reference normal `n`. Record signed error `(q − p) · n`, positive outward on an outer silhouette. Specify the sign for internal lines, e.g. toward an opening. Report coverage, median and 95th percentile absolute error and worst signed sample per feature/view, in pixels and relative to the same registered height. Check the reverse direction for spurious branches.
4. For a horizontal section with image x increasing right, let `dL` and `dR` be model minus reference x at the corresponding edges. Width error is `dR − dL` and center shift is `(dR + dL)/2`. Errors of +3 and +3 px are a translation. Errors of −3 and +3 px add 6 px of width. A shift across unrelated parts warrants rechecking registration before sculpting.
5. Advance when the targeted residual improves beyond uncertainty or meets its tolerance, protected views stay within budget, and structural and motion tests pass. If two plausible matches disagree, inspect depth and part IDs or get another view. Record the decision and worst regression. Never optimize against reported blind results and still call them blind.

## Separate lighting, animation and export

- **Lighting.** Keep neutral geometry, base color, contact shade, key-light bands, specular/glint and linework independently switchable. For an optional face-shadow map, one implementation is to author a scalar threshold field in face UVs. Express the surface-to-light vector in the head frame, use the signed horizontal angle to choose a side and compare its normalized magnitude to the threshold with a narrow smooth transition. Handle overhead light and the center crossing explicitly. Author both sides when asymmetric. This approximation does not establish the video's map representation. A signed-distance shadow map, a geometry distance field and a proximity bake have different jobs.
- **Test controls.** Lock head and camera and sweep the key from left through front to right and back. Record the lit/shadow boundary at nose, cheek and eye, then orbit the camera with head and light stationary. Compare the same surface points by UV or triangle ID. The diffuse shadow mask should stay attached even when foreshortening or specular response changes. Turn the head under a fixed world light to check the coordinate transform. Reject reversed sides, line popping, doubled contact shade or highlights sliding across unrelated parts.
- **Binding.** Verify inverse binds, joint names/order, valid indices, finite nonnegative weights summing to one within the declared encoding precision, and unchanged rest placement. Sample rest, intermediates, extremes, mixed expressions and return. Use the same time steps, warm-up and initial state for secondary motion. With the skeleton overlay off inspect depth and silhouettes from rear and side too. A hand hidden behind a back needs another camera.
- **Release.** Hash and independently reload the shipping artifact with project drawing disabled. Verify transforms, axes, units, node hierarchy, material slots, UVs, normals, side flags and embedded textures. Repeat the overlays on withheld cameras and exercise the promised morphs, rig, attachments or pivots. Report the independent result separately from the intended runtime and any live shader or spring behavior missing there. Run `base/qa/topology_gate.py` for **each relevant primitive** of frozen shape edits. Use `--primitive` for nonzero slots and `--fold-gate` only for comparable local rest shapes. Equal decoded indices and named attributes cannot establish facial flow, morph deltas, absolute mesh quality or visual acceptance. Run the independent [strict triangle crossing gate](../../../base/qa/triangle-crossings.md) on each relevant shipping primitive as well; its strict non-coplanar crossings are not a guarantee of all posed contacts or clearance.

## Map the operation to the repository

Reuse operators in `base/`. Bind one calibration instance under `reference/` and independent new ones under `scratch/` on their respective branches. Main can run without any role. Paths below are relative to `base/`.

| Operation | Existing starting point | What the role or review still supplies |
|---|---|---|
| Explicit cage | `neutral-study/subdivide-quad.mjs` refines polygon faces by Catmull–Clark. `indexed-surface.mjs` in that directory separates indexed UV topology from positions. | Author the semantic face list, track boundaries, keep polygon-to-triangle provenance, remap attributes after topology edits. Refinement returns positions and faces only. |
| Fitting and seating | `fit/head_cage.py` and `model/head-cage.ts` fit/apply a radial deformation. `neutral-study/projected-anchor.mjs` samples an indexed surface along fixed local axes. | Provide calibration, scale (metres vs millimetre offsets), layer filter and anchors. Rebuild a sampler after edits. Outer hits may pick another surface, so isolate the intended one. A miss is unknown. |
| Eyes and ears | `model/orbital.ts`, `model/fixed-eye.ts`, `model/auricle.ts` | Supply orbital measurements, opening loops, eyelid travel, ear root, art and pigments. The fixed-eye `carve` method moves positions on a clone. It cannot remove spanning faces. |
| Locks | `neutral-study/traced-lock.mjs` and `surfaces.mjs` loft paired rails with a supplied normal. `fit/strands.py` and `drawing/strand-guide.ts` support optional angular corrections. | Own rest rails, layer order, twist, cap strategy and colliders. The loft samples a rectangular grid with split seam indices. Check both ends explicitly. A tip row with identical coordinates can create zero-area triangles. Test with angular corrections off first. |
| Volumes and movement | `model/body.ts`, `model/hand.ts`, `rig/humanoid.ts`, `model/weights.ts` and `motion/springs.ts` | Supply profiles, joint locations, rest pose, controls, chains, limits and clips. An implicit volume can guide retopology. Inspect its actual mesh before promising joint loops. |
| Cloth and hardware | `garments/pattern.ts`, `model/seams.ts`, `model/rigid-part.ts` | Own patterns, ease, hem thickness, attachment names, collisions and hardware shapes. Check that required texture coordinates reach the exported mesh. |
| Finish | `drawing/toon-program.ts` accepts palette and shader hooks. `model/contact-shade.ts` bakes proximity shade. | Own art coordinates, face-shadow map and response, masks, motif, colors and export fallback. Test the target renderer separately. |

Promote a new operator only after testing independent profiles without importing another role. Perturb one dimension and check the intended section changes while unrelated sections remain fixed. Perturb only pigment and compare rest positions, indices, UVs and bind data. Prefer a synthetic regression alongside reuse evidence. Never infer a second character's fit from the first one's results.
