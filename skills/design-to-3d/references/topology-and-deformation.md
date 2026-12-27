# Topology and deformation

## Authoring cage first

Start with volumes visible in the front, both profiles and three-quarters. Use symmetry only where the design supports it. Keep asymmetric fringe and ornaments separate. Mark brow, inner and outer canthus, lid margins, nose base and tip, lip corners, chin, ear root and jaw hinge. The character defines the depths and proportions. Transfer the edge flow without copying measurements.

Prefer quads aligned with motion and keep poles away from eyelid folds, mouth corners and critical silhouettes. Edit the broad form first. Add local support only where a lower resolution cannot represent the bend. Pin landmarks, seams and creases during optional edge redistribution. Check foldovers, asymmetry and silhouette changes. Preserve intentional angular features. Keep deterministic correspondence from the source cage to exported triangles, UV splits, weights and morphs.

## Fit named controls, not per-view shapes

Record source/frame, frozen camera and scale, visible semantic landmark or active contour edge ID, pixel observation, confidence and visibility. Reserve whole angle groups before fitting; omit ambiguous, hidden and reserved rows. An illustrated line is not automatically a true surface boundary. Keep generated inference separate from observed footage. With a small, indexed rest cage and a verified low-to-evaluated mapping, use [`fit_handle_system`](../../../base/fit/rest_handles.py) for one bounded joint edit: each observation supplies a real (1 or 2) × K projection Jacobian, target-minus-current pixel delta and confidence in (0,1]. Explicit rest-unit bounds and optional linear graph/ridge regularization constrain the edit; balance views, and reject underdetermined or poorly conditioned *data alone*. The solver does not establish camera, visibility, correspondence or likeness. Recompute real active contours and export P/I after each bounded step, especially saturating controls; reject collisions and worse reserved views. Exercise one named handle independently, preserve attachments and topology, and inspect actual low wire and clay against the references. Keep the existing single-point fit for its narrower task.

## Production patterns, not imported assets

A private read-only inspection of one delivered [game outfit](https://hjtstudio.com/gi/10000007) found an open main front-face shell of 1,042 triangles (excluding mouth interior), a separate thin curved eye-region group of 1,430 triangles, and distinct brow/pigment parts. Its 17,517-triangle completed outfit does not establish a full unclothed-model budget, original editable cage or source hair curves. Nonuniform edge density and its authored normal stream differ from naive geometry normals. Consider original shared orbital skin/aperture boundaries, shallow supported optical patches and separately inspectable facial controls instead of protruding spheres or thick ink shells. Preserve a complete original bare support and compare true geometry clay against fixed artistic shading. The developers' [Guilty Gear Xrd GDC talk](https://media.gdcvault.com/gdc2015/presentations/Motomura_Junya_GuiltyGearXrd.pdf) separately describes artistic vertex normals, local lighting and tone thresholds; it is not evidence for how the other asset was authored.

A measured [anime-body v0.1.0 parameterized generation example](https://github.com/aigamedev916/anime-body/tree/v0.1.0/body_gen) produced 84,012 triangles at its nominal T70k preset. A −4 mm jaw parameter edit generated in about 122 ms on the study computer while preserving topology, UV, weights and stored custom normals; separate eyes retained their geometry and mouth morphs updated. This suggests an original fixed-topology editable base with a shared physical deformation field F for rest vertices and rig joints, and mapped relative morphs F(v+d)−F(v), with separate independent export and real expression/attachment validation. Stored authored normals may require separate review after deformation. Source code and data have distinct licenses; do not copy or redistribute example models, textures, template parameters or game-derived coordinates. Inspect and measure, then author original assets and validate them.

### Existing asset setup versus actual geometry

[Gacha Setup](https://github.com/PaoloESAN/gacha-setup) is a GPL-3.0 Blender add-on for configuring existing, lawfully obtained character assets, not reconstructing their geometry from images. The [latest tagged release observed on 2026-12-27](https://github.com/PaoloESAN/gacha-setup/releases/tag/v3.9.6) is v3.9.6; the current [developer documentation](https://gacha-setup.pages.dev/developers/) describes a v4.0+ API, so do not assume every documented feature exists in the released version. Its [quickstart](https://gacha-setup.pages.dev/quickstart/) separates import, materials and optional rigging; [utilities](https://gacha-setup.pages.dev/utilities/) describe eye-through-hair compositing/AOVs and hair-to-face render shadows using semantic face/hair material slots. [Character controls](https://gacha-setup.pages.dev/character-settings/) separate lighting, outline, rim, shadow threshold/ramp and secondary physics; [face rigging](https://gacha-setup.pages.dev/rigging/) includes shape-key controls, gaze and eyelid bounds. Hair/clothing motion uses damped tracking. These are documented production patterns, not a locally tested Animaker dependency.

[HJT_Shaders](https://github.com/GladiusTyrfing/HJT_Shaders#readme) is another GPL-3.0 setup tool whose authors describe game-derived shader and data reconstruction, not mesh generation. The documented profiles for Genshin Impact and Zenless Zone Zero are available as of 2026-12-27; other listed profiles are in development. Its Blender 5.3+ workflow uses a companion importer and online game data. For example, the [ZZZ shading profile](https://github.com/GladiusTyrfing/HJT_Shaders#shader-features) exposes head-relative face shadow maps, screen-space fringe shadows, independent eye/nose drawing, angle-gated translucent fringe (dither or final-render blend), material-ID lighting bands, rim and outline parameters, and UV/vertex-data semantics that are applied at the model-collection level. These document why appearance cannot be deduced from vertex positions alone. Treat the add-on's code license separately from third-party game-derived data and rights; no installation, copying or redistribution of its game shaders, textures, or models here.

For Animaker, preserve real geometry and verified part IDs. Compare fixed cameras on white/clay, true contour/depth and physical occlusion first, then change lighting, ink, face-shadow/rim/outline or a separately labelled optional artistic pass. Eyes visible through a fringe in a stylized reference may be a render-layer effect, not proof of an opening or an eye outside the head; never fit the physical mesh to that compositing artifact. Keep neutral geometry as the default, use named material roles and scoped rig stages, and test actual gaze/blink and later hair/cloth motion independently in the real export. Do not import GPL code, game assets or shaders from this example.

## Counterexamples that must fail review

| Claim | Falsification check |
|---|---|
| “We added socket loops.” | Hide the eye and hair. Inspect the bare mesh, named loops, shared boundary indices and a cross-section. Reject a depressed closed sheet or a disconnected lid patch. |
| “The new skull fits better.” | Hold camera, rig rest pose, projection, scale, outline pass and source registration fixed **across both assets**. Score fresh real captures in held-out angular intervals, separating width from centre drift and visible cheek from collar/neck. Compare real rendered silhouettes with the reference. |
| “The eye problem is fixed.” | Test front, both sides, posterior transition, in-between angles and half-blink. Hide hair. Compare depth/part IDs and the ink/material pass separately. Verify gradual occlusion by the cheek and temple. Reject a recolored sclera sliver, abrupt loss of the far iris or broken mirrored winding. |
| “This exports.” | Load the exact GLB in an independent viewer without the project runtime. Articulate the jaw, blink and turn the head while the camera stays still. Verify topology, normals/material side, UV/weights, animation and optional render-layer dependencies. |

When source drawings contradict one another, choose one stationary 3D structure, record the trade-off, and add only narrowly scoped, explicitly optional view-dependent ink. Never correct each source frame independently merely to improve overlap.

## From section bands to moving apertures

These are implementation choices. For the visual evidence and its limits, see [the timecoded study](cube-to-sorin.md).

1. **Section the block.** Lay out midline and depth, eye band, brow, cheek, jaw, temple, back of skull, nose base and mouth heights. Move whole rows to set forehead projection, cheek turns and jaw taper. Save this faceted object. A subdivided box can supply volume while still having no semantic loops.
2. **Replace a patch.** Mark a skin perimeter around each future opening. Delete the spanned faces, build a smaller cyclic rim through the landmarks and bridge corresponding samples with quads. Align corners first, then resample the intervening arcs. Distribute count changes in flatter regions. Mirror only intended symmetry, weld the center seam once, correct reflected winding and test each side. Reject duplicate or buried faces across holes.
3. **Direct the flow.** Widen the upper orbital bands into the brow and lower bands toward the cheek. Run narrow columns between inner corners down the bridge, wrap around the nose base and leave room between it and the upper lip. Carry a second circuit around both mouth corners into cheek and chin. Turn rims inward for lid thickness and lip depth. Seat separate optical parts behind the rim. For speech, connect both lip rims to an interior and preserve the corners as the jaw rotates. Keep lash, iris, catchlight, fold and ear ink independently visible for diagnosis.
4. **Give the ear depth.** Place its root using the profile. Extrude a rim, inset a bowl, shape the forward notch and taper the lobe. Inspect the back return, attachment and the gap behind the ear with hair off. Declare a welded junction or a separate embedded part. Test clearance with hair on.
5. **Prove adjacency.** On the authoring mesh walk each named cycle by vertex ID. Each vertex has two neighbors *within the cycle*. An exposed boundary edge has one incident face. An interior edge has two oppositely oriented uses. After turning in a wall, its outer rim is interior. Check the wall's far boundary separately. Inspect vertex fans, duplicate faces, nonzero area and declared seams, including at poles. A UV split in exported triangles needs a map back to authoring IDs before evaluating connectivity.
6. **Subdivide and test.** Record the actual rule, support edges, crease weights and level. Save the evaluated result separately. Compare aperture area, corner positions, profile depths and chin curvature against the cage under identical cameras. Correct shrinkage at the coarsest responsible level. Blink each side along the corneal surface at rest, halfway, closed and reopening. Check lid contact and lash clearance in section, then asymmetric smile, jaw open and combined motion. Fail on light leaks, buried pupils at rest or lip corners pinching shut.

### Small control for an aperture test

Use two concentric counterclockwise squares at z = 0 with half-widths 2 and 1. Bridge corresponding edges with four quads and duplicate the fixture, filling the duplicate's center with a fifth quad. Run `subdivideMesh` zero, one and two times. At each level walk the one-face edges and sample a triangulated copy along +Z using `projectedSampler`.

| Test | Open patch | Filled control |
|---|---|---|
| Boundary cycles | Outer and inner | Outer only |
| Depth at (0, 0) | `null` | 0 |
| Depth at (1.5, 0) | 0 | 0 |

Treat zero as a valid hit. On a full head a ray through the rim may hit the skull behind it. Restrict this test to the front patch, inspect depth and use the wall adjacency test for a recessed socket.

For an observed eyelid or other margin, trace the true non-convex upper/lower edge in supported source columns; [`visible_edge_samples`](../../../base/fit/paired_eye_rails.py) excludes unknown columns rather than replacing the contour by a convex hull. Use the same module's `station_ring` to resample two independently authored closed 3D rails between matching named anatomical anchors; `make_layers` preserves tangential offsets and applies a caller-specified minimum wall clearance only at selected stations. Real winding, local dimensions and finite data are checked; local correspondence is not proof of non-crossing, optically correct eyes, or a full-head artistic pass. Inspect physical exported triangles, all layer/pose contacts and withheld views before accepting. The same paired-rail operation is independent of role, scale and chart handedness.

## Independent ocular depth and closed-expression QA

A local eye-part intersection result of zero is not proof that the eye is
covered, that the face wall correctly occludes it at rear-oblique angles,
or that the projected shape matches the design. Use this procedure for
actual physical eye assemblies or an analogous supported moving aperture.

1. **Freeze the evidence.** Bind the real baseline and candidate asset hashes,
   fixed camera matrices, framing, pose, side correspondence and material
   visibility rules. Load ordinary GLB independently. Compare bare head,
   hair-on, and actual head turn under fixed camera. Keep neutral standard
   material and depth-tested semantic IDs for the real optical shell/back
   and walls, upper/lower lids and lash. Record any parts deliberately
   hidden for a bare diagnostic. Generated backing views are inferred and
   need their own registration; they are not the original turnout camera.
2. **Reproduce actual visibility numerically.** Decode real indexed triangles
   and evaluate node-world, skin/inverse-bind, weights and requested
   morphs. For an upright horizontal orthographic camera with +Z forward,
   looking towards the subject, yaw θ and lateral x/anterior z give screen
   right `u = x cos θ − z sin θ` and view depth
   `d = x sin θ + z cos θ`. Intersect the actual triangles with each
   physical horizontal row, project their segments to (u,d), and choose
   the nearest visible depth at the sampled ray (larger d for camera on
   +Z). Use the actual pixel centers, scale, culling and material sides;
   if the ID shader is double-sided but standard material is not,
   document that difference. For perspective or tilted cameras, use the
   actual camera ray/plane basis, not this axis-aligned formula. An empty
   row gives no eye information.
3. **Prove the depth diagnosis before editing.** Require acceptable
   rendered-versus-computed visibility agreement. Then attribute exposed
   fragments to actual optical triangle IDs and test the responsible
   head-wall segments at corresponding posterior depths. Preserve signed
   ray direction, physical scale, side, pose and triangle provenance.
   A selected section endpoint or nearest point approximation is not a
   proof of a global clearance or an anatomical minimum.
4. **Edit one fixed source.** For a low-cage intervention, propagate the
   control influence through the same subdivision stencil and actual
   triangle barycentrics. Protect the appropriate previously established
   nonorbital boundaries and attachment IDs for that local edit; check
   mirrored ordering rather than assuming it. Preserve high-detail
   correspondence, test every registered view without changing camera
   or hiding a component to pass.
5. **Measure shape as well as visibility.** Compare both sides from front,
   oblique, profile and rear-oblique directions. Report visible optical
   ID area at both declared segmentation thresholds, bounding boxes,
   full-frame standard captures and consistent source crops. Treat the
   inner/outer eye corners, iris center and temporal white wedge as
   distinct observations; exposed pixel count alone is not anatomical
   width. Inspect forehead/temple silhouette, reverse-shell lines and
   actual lash/head contacts, both with hair and without.
6. **Test actual expression sequences and global geometry.** Sample full
   blink from open through closed and reopening, using at least 19
   discrete weights for initial eye-specific diagnostics, both sides,
   and actual AnimationMixer controls. Include actual keyframe/extremal
   states, coupled expressions and densely sample around closest
   approaches or discontinuities. These samples do not certify a
   continuous sweep. In a closed physical globe design, verify actual
   closed topology, winding and positive volume; separately check
   lid/globe, lash/its lid, and neighboring head skin against every
   eye primitive. Report true corneal residual pixels including
   full closure, and added/removed real triangle intersection IDs
   relative to baseline even if total does not change. Keep intended
   root/inserted contacts explicit. Use the existing [strict crossing
   gate](../../../base/qa/triangle-crossings.md) on actual common-space
   posed arrays; test coplanar overlaps, near-clearance, and swept
   contacts separately when relevant.

A real local correction can improve several frontal/rear visibility
metrics and still create a source-visible oblique mismatch, a closed-eye
light leak or new lash-to-head intersections outside the original test
region. Reject that candidate instead of using a smaller visible-ID area
or a group-local zero count as the whole-model approval. Retain the
previous accepted source and document the measured trade-off.

## Hair and other layered strips

Work from a fitted bare support. Define the cap boundary, part and exposed ears. Fit the close underlayer before broad outer masses, then add fringe, side pieces, rear overlaps and small accents as the design requires. Apply the same approach to feathers, overlapping leaves or plated skirts using their own attachment surfaces.

- **One record per lock.** Assign a stable ID, layer, side, neighboring IDs and over/under relationships at named crossings. Record root footprint on the support (triangle ID, barycentrics and signed offset per root edge), emergence tangent, ordered left/right rail samples, bend and widest section, twist, thickness, tip position and tangent, observed views and hidden intervals. Give even inferred locks IDs. A missing measurement stays unknown. Rebind on support topology changes.
- **Shape a surface.** Parameterize both rails by matching landmarks and normalized arc length between them. Use extra rows at turns. For row `s` let `C=(L+R)/2` and `W=(R-L)/2`. Sweep the section `C + W cos θ + N h(s) sin θ` where `N` is a unit normal to the tangent and width. Transport the previous frame along the path, reproject across the tangent and apply authored roll consistently to the section. Avoid a second rotation if roll is already in the rails. Keep normal signs continuous. Reject a zero tangent or crossing rails. A curved open ribbon can use just one arc. For an explicitly designed cubic centerline, thin convex front and flatter back, and genuinely single-point tip, use [the opt-in tapered lock](../../../base/neutral-study/tapered-lock.md). Compare curve parameterization, transported frame, cross-section and resolution separately; check dense guide samples and actual triangles, including adjacent locks. Existing centripetal sweeps remain available. The legacy [`strand` repair](../../../base/neutral-study/legacy-strand.md) now uses the same transported frame core and makes explicit zero width a genuine apex: the old straight X example had 1,024 degenerate triangles, the fixed actual GLB has none. Preserve legacy positive-width UV/section compatibility, and use the closed tapered lock when the intended authored profile is a thin flat-backed point. This input-specific bug is not a proven cause of any existing hairstyle’s wrinkles.
- **Finish the ends.** Plant the root under the cap or at its intended visible seam. Let it leave tangentially, then lift for overlap. Vary width and depth independently, turn the tip through its last sections and terminate a pointed solid with **one** apex connected to the last positive-area ring. Join the longitudinal seam and cap any other open end. Avoid collapsing a whole quad row onto one point. For an intended sheet, specify its boundaries, backside material and edge treatment.
- **Coordinate a layered rest-shape correction.** When changing an exterior silhouette, find which actual component controls it and consider applying a common fixed rest-space coordinate map to every affected inner/outer surface and attached stroke, before weights are bound. Prefer a provably monotone or invertible mapping, protect garment depth/attachments, preserve vertex/UV correspondence, and retest exact triangle contacts; a smooth continuous map may still produce discrete or posed collisions. See [the shared operation](../../../base/neutral-study/rest-coordinate-map.md). If a smooth sweep develops kinks only after clearance corrections, compare actual stations before and after each operation; the [continuous layered-clearance contract](../../../base/neutral-study/continuous-cross-layer-clearance.md) proposes joint smooth controls and explicit infeasibility rejection, not an implemented general solver or collision-free guarantee.
- **Inspect every ID.** Save isolated wire and shaded views, root/middle/near-tip sections, then cumulative layers and an assembled ID pass. Check attachment distance, gaps at the part, taper, twist flips, face orientation, exposed underside and section area. Confirm crossing order by depth before scoring visible tips. Inspect eye windows, cheek hooks, ear exposure, nape spacing and rear silhouette from both directions. With motion, constrain roots and test lag, reversal, return to rest and collisions. Derive ink and glints last. Changing the camera must leave the neutral vertices fixed.

## Branches, joints and extremities

- **Trunk.** Extrude successive cross sections through neck, collar, shoulder girdle, ribs, waist and pelvis. Measure width, front and back depth, center and tilt separately. Open lateral patches for arms, redirect shoulder rows over the deltoid into the armpit and bridge the pelvis between two thigh roots. Continue through elbow, wrist, palm and a temporary finger block, then hip, knee, calf, ankle, heel and forefoot. Check both profiles, negative spaces and balance before increasing resolution.
- **Bends.** Place support rows on both sides of the flexion axis. Space the outside for stretch and leave room for compression inside. Redirect twists gradually along the limb. In bind, half and full flexion, compare cross sections perpendicular to the local bone just above and below the bend. Inspect the crease itself for inversion, self-contact, lost volume or a sharp kink. Try shoulder elevation plus elbow flexion, hip flexion plus knee bend and a wrist twist. Fix the pivot and topology before compensating with weights or correctives.
- **Hands.** Flatten the palm into an arch, split the distal row into finger roots, bridge webs at staggered depths and branch the thumb from the side on an opposition axis. Place knuckle and phalanx supports and round the pads. Check mirrored normals, finger spacing, thumb-to-fingertip contact, open spread, curl, fist and two raised fingers from palm, back and edge. Check a partial curl for webbing that stretches like a sheet. Keep the palm and fingers in a continuous low cage, with sparse palm/back faces and local support around the MCP, PIP and DIP finger joints; carry the thumb-web edge flow continuously into the palm. Close nail-tip and fingertip geometry with intentional boundary/support rows rather than dense arbitrary faces. Overlay this actual wire on registered palm, back and side references, and recheck whole bone-driven hand curl and fist at intermediate poses.
- **Feet.** Turn ankle sections into heel, arch, ball and toe box. Separate toes where exposed or independently moving. Inspect from the sole and side. Test heel and forefoot contact, ankle flexion, toe roll, shoe clearance and foot sliding in stance. Document intentional simplifications under permanent covers.

## Skins, shells and detail

1. Freeze the accepted support. Draw panel boundaries in its local coordinates, sample the underlying layer and offset along continuous normals by the designed ease. Relax tangentially with seam anchors fixed. At concavities test for crossed offsets and intersections. Fit each new layer over the actual layer below.
2. Keep distinct entry points for base layer, sleeves, outer garment, closures and accessories. Bridge inner and outer rims at visible hems, armholes, lapels and cuffs. Separate the shoe sole, upper, tongue and crossing laces when they affect silhouette or contact. Cut real holes through buckles that must thread a belt.
3. Reserve mesh relief for visible profiles, parallax, contact or moving parts. Carry fine ribbing, stitches, paint and highlight shapes in surface coordinates when appropriate. Inspect UV seams, distortion and texel scale on a bent sleeve with a checker and with final paint. Toggle relief, contact shade and ink separately.
4. Transfer weights from corresponding support triangles only as a starting point. Normalize, then adjust around joints, hems and separate moving panels. Parent rigid hardware in bind space. Test layer-by-layer and assembled with arms raised, crossed and behind the back, a crouch and a head turn. Check triangle intersections and signed gaps along seams and under straps. Record intended contacts separately from penetrations.

## Transfer to noncharacters

For a **hinged housing**, trace sections of the base and lid separately. Inset the opening, remove its fill and bridge to the inner wall. Measure wall thickness through corners. Bevel only supported edges, preserving the mating plane and hinge bore. Seat a separate pin and align the lid pivot with the bore in local space. Inspect the section with the pin hidden. Sweep from closed to open, sample the closest approach more densely and test the reverse path. Compare minimum gap against the specified clearance, allowing only intended stops or contact. Recheck the axis, aperture and swept volume after export. A static shell needs no pose pass.

For a **flexible cable or handle**, sweep measured sections along the centerline, anchor both sockets, then test for frame flips, flattening and self-intersection at the tightest bend. Compare the negative space under the handle as an interior contour. Use articulation or flex tests only where the design requires them.

## A worked production study: head first, then layers and motion

The [frame-by-frame case notes](cube-to-sorin.md) separate the visible stages of *Cube to Sorin* from possible implementations. Use the [checkpoint protocol](checkpoints.md) independently on the calibration character and each of the two new character studies. Keep measured inputs and outputs local to each role.
