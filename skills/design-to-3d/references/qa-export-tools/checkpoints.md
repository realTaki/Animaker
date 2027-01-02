# Checkpoints, visual evidence and geometric QA

## 2. Stage snapshots (recommended milestones)

Start each static shape iteration with fixed-camera CPU silhouettes. Inspect the visible-edge wireframe, neutral shading, and current material pass from the same cameras at meaningful stages; these captures need not all become permanent versions. At the first coarse-cage pass and after each meaningful shape change, project visible indexed wireframe, semantic domain loops and named landmark vertices directly over the registered original reference images at front, oblique and profile cameras. Use a separate hidden-edge convention and compare the same evaluated surface in clay. Fast silhouette masks complement this indexed geometric evidence. `python base/qa/render_views.py MODEL.glb OUT --yaw 0,45,90,180 --passes mask,clay,wire` makes all three without a browser; [`panel_check.py`](measured-steps.md#every-round-of-shaping) lays the wire on the drawn panels.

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

For an artifact visible only on rotation or in motion, see the [LUKA case study](../../../../references/luka-multiview-motion.md) for a flat-pass vs. toon-pass diagnostic and a rigid-platform stance test. These are candidate checks, not universal thresholds.

### Optional Blender snapshot helper

If you are authoring in Blender 4.3+ (Cycles + Freestyle), [capture_checkpoint.py](../../scripts/capture_checkpoint.py) captures `shaded.png`, `neutral.png` (clay), `wire.png` (visible mesh edges on clay), and `capture.json` (camera/projection matrices and mesh counts) from a baked `.blend` copy:

```sh
blender -b --factory-startup --disable-autoexec "$SNAPSHOT" --python-exit-code 1 \
  --python skills/design-to-3d/scripts/capture_checkpoint.py -- "$OUT"
```

Bake modifiers/pose on a disposable copy first (disable subdivision for the cage pass) and verify `camera_world_rows` and `projection_rows` in `capture.json` match across rounds. Write captures to scoped job scratch, or pass `--overwrite` to replace an unneeded scratch capture after its comparison; never overwrite an authoritative milestone.

**Smoke test**: Give the default Blender cube a colored material, camera, and light. In Edit Mode, select all and subdivide with two cuts, then save a temporary snapshot and run the command above. Expect 56 vertices, 108 edges, and 54 quad faces, with gray clay and a 3 × 3 grid on each visible side. Changing the lens on a second snapshot should change the projection matrix. The helper stops on a live subdivision modifier, or on a reused output path unless `--overwrite` is given.

### Milestone retention and teardown

Follow the repository [retention agreement](../../../../AGENTS.md#retention-and-publication). The stage table is a set of useful inspection points, not a requirement to archive a mesh at every stage.

1. For each retained model milestone, record the exact code commit, role parameters/configuration, generating command, input hashes/locations, applicable seeds, tool versions, and a compact actual acceptance receipt. Keep original inputs and any generated observations actually needed for replay; mark inferred imagery and hidden or unsupported surfaces as such.
2. Keep selected current/final/user-approved models and necessary native authoring state for unrepeatable manual edits; retain material formal comparison evidence, including failed/STOP trials, exact outputs when required by the protocol, and only the useful matched diagnostic views. Keep rollback recipes in Git instead of retaining a binary or binary-diff chain for every code edit.
3. Use an existing scoped `dist/` or `.scratch/` work area for temporary exports, baked Blender copies, render crops, caches and diagnostics. When a needed output can be regenerated from its retained recipe, verify the required byte identity or specified native/visual evidence equivalence. If replay is uncertain, preserve the unique necessary state; do not claim exact reproduction or replace required exact evidence with a new fit.
4. Once a stable milestone/transfer is verified and no active job or review requires the temporary files, remove replaceable GLB/BLEND/render/cache intermediates within the authorized retention scope. Preserve approved/delivered models, unique originals and material evidence. At close, record retained paths and actual filesystem recovery, not just relocation.

## 3. Triangle complexity and density

- Distinguish **authoring polygons** (quads/control meshes) from **exported indexed triangles** (including optical layers, hair, and outline shells).
- Count triangles from an independently reloaded GLB. Include optical surfaces, ink/outline shells, and any hidden geometry, and break the total down by head/features, hair, body, clothing, and accessories.
- Check coarse whole-form shape before increasing subdivision density; add loops locally where shape or deformation needs support rather than globally over-subdividing.
- Working engineering guide for full characters: ~10–20k initial faces, refining for quality as needed, then optimizing toward <=60k when quality is preserved. Choose head/hair density from the measured quality–complexity frontier.

## 4. Whole-form visual review

Label the accepted scope: a coherent silhouette/parameter scaffold is useful for local editing; final form also needs source-specific anatomy, feature depth, layer/seam continuity and posed geometry. Inspect local residuals in the indexed overlay, then verify the whole form again.

- Review the **bare head** first (cranium/forehead, cheeks/jaw/neck, brow/eye recess, nose–lip–chin profile, ear attachment), then **major flowing hair pieces** (part/crown, broad fringe, side and rear silhouettes, overlaps, scalp coverage), before fine locks, pigment, and ink.
- Show reference above render plus a clean contour/interior-feature overlay (e.g., red = source only, cyan = model only, white = overlap) at normal view size and enlarged crops of the worst regions.
- For hair, review several independently editable broad pieces first: root/mid/tip sections, thin crescent or leaf profile, smooth cubic/centripetal guide, transport and real overlap. Choose a concealed liner only for genuine coverage gaps. A fixed-light clay turntable, contour overlays and separate textured/toon turntable make both flow and shading easy to assess. To diagnose wrinkles, compare curve parameterization, section frame continuity, and actual foldovers against shader/ink strokes.

For a named clip intended to remain fully inspectable, choose a fixed camera from the union of sampled evaluated bounds. Record minimum projected extent and semantic visible coverage against task-specific requirements, including sampled occluders. Distinguish framing from self/other-moving occlusion, actual contacts, intended-control gates and extreme stress; sampled coverage alone does not certify motion. In headless tooling verify the installed API/version, avoid unnecessary GPU probes and order frame names numerically. See [source-reviewed QA patterns](../../../../references/source-reviewed-character-methods.md#separate-screen-appearance-geometry-and-motion-coverage).

## 5. Measuring visible differences

For a sheet of drawn panels start with [`panel_check.py`](measured-steps.md#every-round-of-shaping): it needs no manifest or masks and prints the width error and centre shift of step 1 for every tenth of the height.

Use [base/qa/multiview_diagnostics.py](../../../../base/qa/multiview_diagnostics.py) (or an equivalent overlay script) for registered multi-view error boards:

1. **Separate registration from shape**: On a horizontal section (`+x` right), with left/right edge errors `dL` and `dR` (model minus reference), **width error** is `dR - dL` and **center shift** is `(dR + dL) / 2`. Uniform shifts across unrelated parts point to camera registration drift rather than sculpting error.
2. **Silhouette and interior metrics**: Score observable-mask IoU and both observed boundary-distance directions (median, P95, worst sample); inspect signed missing/extra areas and projected interior lines (eye rims, lips, ear, hair gaps). For explicitly corresponding landmarks or rails, measure signed error along the reference normal. The generic raster heatmap measures Euclidean projected distance in pixels, not metric surface depth or normal displacement.
3. **Unknown regions**: Score only observable pixels; display occluded/cropped regions in gray.
4. **Feature ledger**: Keep a compact record per important feature: intended shape, matched view/pose, current discrepancy, evidence and verdict. A closed silhouette can still have a recessed side eye or a distorted palm. Anchor repeatability and actual visible geometry provide context for each numerical residual; a separate visual judgment complements it. If a detector changes feature identity or a point becomes occluded, re-extract comparable evidence or flag uncertainty.
5. **Focus edits**: Prioritize the one or two largest whole-form discrepancies per round; refine fine local metrics once overall proportions read well.

**Judge identity-critical contours independently.** Overall overlap is a broad check, not a likeness verdict. Compare each semantic contour span and profile with signed distance/P95, supported tangent and curvature changes and meaningful extrema; check internal eye/lip/ear features and proportions independently. Review paired held views visually without the global score as a cue, and keep a material local regression a rejection even when total IoU improves. Choose tolerances for the source and feature rather than imposing one pixel or IoU threshold on every face. [Q2/e10](../../../../researches/Q2/e10/experiment.ipynb) and [Q9/e17](../../../../researches/Q9/e17/experiment.ipynb) illustrate why contour and anatomy evidence must accompany global metrics.

### Registered visual-repair loop

Use a short local diagnostic loop; OpenCV or the existing CPU NumPy/SciPy/Pillow implementation can measure the same image evidence.

- **Freeze the comparison.** Keep source registration, pose, camera angle/target/lens or orthographic span, crop, image dimensions, scale and material/light settings fixed. Where genuine observations permit, prefer reserving two or three distinct angular ranges and a light direction; otherwise report incomplete coverage. Mark generated interpretations as inferred, and contradictory or occluded support as unknown unless independently qualified. Do not reframe or relight a candidate to improve its shape score; opened holdouts become regression views if used for another edit.
- **Capture and measure.** Reuse [render_views.py](../../../../base/qa/render_views.py), e.g. `python -B base/qa/render_views.py CANDIDATE.glb dist/diagnostics/round-02/render --like dist/diagnostics/round-01/render/views.json --passes mask,clay,wire,parts,depth`. Repeat the baseline pose, part selection and culling flags: `--like` locks cameras/frame, not these other settings. Get ordinary stock color under matched materials/light separately where appearance matters. Run the [multiview diagnostics](../../../../base/qa/multiview-diagnostics.md) with `python -B base/qa/multiview_diagnostics.py MANIFEST.json dist/diagnostics/round-02/board`. It produces one board with (1) aligned source and actual silhouette masks, observable IoU and two-way boundary error, (2) fixed-range signed missing/extra pixel heatmap, optional separately displayed actual rendered linear depth, (3) up to two localized opposite-sign anomaly crops, and (4) a montage of supported front, oblique, profile and rear views. RGB differences diagnose appearance only when pose, registration, materials and illumination agree. Neither an AI image nor a pixel heatmap establishes metric reference depth or mesh penetration.
- **Repair and recheck.** Pick one or two substantial semantic residuals, inspect their actual vertices/loops, part ownership, sections and physical contacts, then adjust the relevant editable curve, profile or patch with neighboring interfaces protected. Compare the same local and whole-form measurements before/after, including regressions in other views and native pose/contact where relevant. If one or two focused revisions yield no useful progress, reconsider observation, representation or fit rather than endlessly tuning a scalar. Preserve the prior viable recipe/state and compact material comparison evidence, source/camera/pose/edit identities and scoped acceptance receipt. Use the [milestone rule](#milestone-retention-and-teardown) for generated intermediates; do not archive each trial.

**Actual evidence and limits.** [Q7/e4](../../../../researches/Q7/e4/experiment.ipynb) reports unused-frame errors 1.4–2.4% of height under frozen cameras versus 0.5–0.7% when each frame chose its angle. [Q9/e17](../../../../researches/Q9/e17/experiment.ipynb) achieved nearly 98% held silhouette IoU but lost torso anatomy and introduced contacts. A read-only, post-hoc replay of the five frozen held angles in [Q9/e98](../../../../researches/Q9/e98/experiment.ipynb) compared 15 actual mask pairs (neutral, A, B): native OpenCV 4.10 and canonical pixel counts, IoU, boundary arrays and measured L2 distance-transform values agreed exactly (all 40 original mask/RGB hashes verified). The complete diagnostic replay took 6.55 s, not fitting time. Neutral at yaw 115°/pitch 25° had IoU 1 despite 1.684 mm actual common-visible depth error. Mean source-to-candidate boundary P95 improved from neutral 6.201 px to B 4.218 px; held common-depth MAE did not improve over neutral. The original e98 fits still rejected (A 4/8, B 5/8 absolute, B 5/7 comparative). The post-hoc diagnostic receipt is SHA-256 `684193f96df031ae86652a875f9773283a50717b46ffc2cb29d614ea199096f3` (retained privately). This confirms the image operations on that fixture, not an autonomous repair outcome, new formal Q/e, or general success gate.

## Core geometry and export checks

| Feature | What to verify |
|---|---|
| **Socket loops** | Hide eyes and hair; inspect the bare mesh, loop rings, shared boundaries, and cross-sections so sockets are real openings rather than depressed closed sheets. |
| **Cranial fit** | Compare baseline and candidate with identical camera/scale/registration; separate width error from center shift and cheek silhouette from neck/collar. |
| **Eye visibility** | Check front, obliques, profiles, and half-blink with hair off; verify gradual cheek/temple occlusion, a smoothly receding far iris, and consistent mirrored winding. |
| **Portable export** | Load the exported GLB in a standard viewer with custom shaders off; test blink, jaw, and head turn to verify normals, culling side, UVs, weights, and morphs. |

When reference drawings disagree, pick one consistent 3D rest shape and use narrowly scoped optional ink/shading adjustments rather than per-view geometry warping.

## Revision workflow

- **Whole-form before fine detail**: Use the [whole-form visual review](#4-whole-form-visual-review) to verify overall head proportions (cranium, cheek/jaw/neck, brow/eye recess, nose–lip–chin profile, ear placement) first, then the hairstyle made from flowing major fringe, side and rear pieces, with concealed backing only where necessary. A useful starting sketch is roughly a dozen to twenty expressive broad locks, not a fixed count; let their silhouette, spacing and overlap determine whether more are useful. Add fine locks, pigment and ink last.
- Compare candidate and baseline at identical registered cameras. Overlay reference outer contours and visible interior lines (eye rims, ear, lips, hair gaps) onto the actual mesh projection:
  - Distinguish **width error** (`dR - dL`) from **center shift** (`(dR + dL) / 2`) — a uniform shift usually indicates camera registration offset rather than shape error.
  - Score foreground/background mismatch on observable pixels only, and leave occluded or unknown regions out so hidden surfaces keep their shape.
  - Compare neutral clay geometry separately from toon shading, shadow ramps, and ink outlines, so 3D flaws stay visible.
- Use residuals across views to edit **one shared stationary 3D surface** so the same form reads naturally from each camera. [Q2/e4](../../../../researches/Q2/e4/experiment.ipynb) shows why true interior correspondences improve front-depth identifiability while extreme grazing uncertainty remains. After an important geometry or rig change, compare the same rest-pose overlay with the previous round; then inspect posed close-ups, such as a tilted head or bent limbs, to catch deformation issues outside the rest view.
- When editing high-detail geometry through a coarse cage, preserve fine residuals (e.g., via `base/neutral-study/cage-edit-propagation.mjs` or equivalent subdivision delta transfer) and recheck attachments and intersections.
- Preserve the exact authored/exported relative morph arrays in retained source or evidence. Summing endpoints and rounding the result can lose their original precision.
- When connectivity changes, version the topology and remap the rig and bindings onto it; keep reproducible changes in the recipe rather than creating a permanent binary copy of every intermediate topology.

**Local correction from signed support.** When the visible target region can be reliably marked, measure signed left/right intervals, top/bottom bounds and actual visible-edge deviation at fixed camera rows; use the resulting direction to fit a small editable region with its attachment fixed. Recheck both local and global shape, then held-view and physical contacts. In [Q7/e6](../../../../researches/Q7/e6/experiment.ipynb) on a naturally erroneous prior Akane ear, the same 65 edits chosen with regional support reduce held contour14.38%, but true p95 only8% (3/4 reject). Local annotations were source-assisted: qualify them and abstain on occluded support. This is a measured operator case, not evidence for a matched autonomous-agent outcome.
