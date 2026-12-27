# Topology and deformation guide

Practical topology, aperture, hair layering, and rigging patterns for stylized anime characters (with brief notes on props/garments).

## Authoring cage first

Start with major volumes visible in front, profiles, and three-quarters. Use symmetry where appropriate and keep asymmetric bangs/ornaments separate. Anchor key landmarks early: brow, inner/outer canthus, lid margins, nose base/tip, lip corners, chin, ear root, and jaw hinge.

- Prefer quads aligned with motion and keep poles away from eyelid folds, mouth corners, and critical silhouettes.
- Nail broad form first; add local support loops where curvature or deformation requires them.
- Pin landmarks, seams, and creases during edge relaxation, and check foldovers and silhouette drift after smoothing.
- Keep a deterministic correspondence from the coarse authoring cage to subdivided and exported triangles, UV splits, skin weights, and morphs, so edits and attributes carry through reliably.

## Fitting named controls across views

With a coarse indexed rest cage and known low-to-high mapping, [`fit_handle_system`](../../../base/fit/rest_handles.py) solves a bounded joint edit from 2D projection Jacobians, target deltas, and confidences in `(0, 1]`, with explicit rest-unit bounds and optional graph/ridge regularization. Omit occluded rows, balance views, recompute active contours after each bounded step, and inspect both wireframe and clay against the references.

## Production reference patterns

- **Layered open face & custom normals**: Inspecting a delivered game model (Lumine `10000007`) shows an open front-face shell (1,042 T excluding mouth interior), a separate thin curved eye-region group (1,430 T), distinct brow/glint parts, and custom authored vertex normals that differ substantially from naive geometry normals (similar to the artistic normal workflows described in the [Guilty Gear Xrd GDC talk](https://media.gdcvault.com/gdc2015/presentations/Motomura_Junya_GuiltyGearXrd.pdf)).
- **Parameterized topology & normal transport**: Fixed-topology parametric bases (such as [anime-body](https://github.com/aigamedev916/anime-body/tree/v0.1.0/body_gen)) show fast rest edits (~122 ms on an 84k-triangle mesh) while preserving topology, UVs, weights, and custom normals. Under a smooth locally invertible rest map `F`, transport authored normals via `normalize(J_F^-T n)` and transport relative morphs via `F(v + d) - F(v)`.
- **Shading & compositing setup patterns**: Production Blender tools such as [Gacha Setup](https://github.com/PaoloESAN/gacha-setup) and [HJT_Shaders](https://github.com/GladiusTyrfing/HJT_Shaders) separate geometry from appearance controls—using semantic face/hair material slots for head-relative face shadow maps, screen-space fringe shadows, eye-through-hair compositing, rim lighting, and outline thickness. In Animaker, verify bare geometry, true contours, and physical occlusion in clay first, then layer stylized shading/compositing controls on top as toggleable passes.

## Core geometry and export checks

| Feature | What to verify |
|---|---|
| **Socket loops** | Hide eyes and hair; inspect the bare mesh, loop rings, shared boundaries, and cross-sections so sockets are real openings rather than depressed closed sheets. |
| **Cranial fit** | Compare baseline and candidate with identical camera/scale/registration; separate width error from center shift and cheek silhouette from neck/collar. |
| **Eye visibility** | Check front, obliques, profiles, and half-blink with hair off; verify gradual cheek/temple occlusion, a smoothly receding far iris, and consistent mirrored winding. |
| **Portable export** | Load the exported GLB in a standard viewer with custom shaders off; test blink, jaw, and head turn to verify normals, culling side, UVs, weights, and morphs. |

When reference drawings disagree, pick one consistent 3D rest shape and use narrowly scoped optional ink/shading adjustments rather than per-view geometry warping.

## From block to moving apertures

1. **Section the block**: Lay out horizontal bands for eye, brow, cheek, jaw, temple, skull back, nose base, and mouth. Shape forehead projection, cheek turn, and jaw taper before cutting openings.
2. **Cut and bridge openings**: Mark the skin perimeter around each eye/mouth opening, delete interior faces, place the cyclic rim through anatomical landmarks, and bridge with quads (aligning corners first). After mirroring, weld the center seam once and verify consistent winding. Leave each hole clear of buried or duplicate faces.
3. **Direct edge flow**: Widen upper orbital loops into the brow and lower loops into the cheek; run clean vertical columns down the nose bridge and wrap around nose base and mouth corners into the chin. Turn rims inward for lid thickness and lip depth, and seat optical parts behind the rim. For speech, connect both lip rims to an interior cavity and preserve the mouth corners as the jaw rotates. Make lashes, iris, catchlights, folds, and ear linework individually toggleable for inspection.
4. **Ear depth**: Place the ear root from the profile, extrude the rim, inset the bowl, shape the notch/lobe, and inspect the rear return and gap behind the ear with hair off, then check hair clearance.
5. **Verify adjacency & subdivision**: Check that each opening rim is a clean cycle (boundary edges have 1 incident face; interior edges have 2 oppositely oriented faces), with unique faces of positive area. When checking connectivity on exported triangles, map UV-split vertices back to their authoring IDs first. For subdivision, record the scheme, support edges, crease weights, and level. After subdividing, compare aperture area, corner positions, and profile depth against the coarse cage to correct shrinkage at the coarsest responsible level.

### Quick aperture sanity control

Two concentric CCW squares at `z = 0` (half-widths 2 and 1) bridged by 4 quads vs. a filled control with a 5th center quad. After 0, 1, and 2 Catmull–Clark subdivisions, walk the one-face edges and sample along `+Z` via `projectedSampler`:

| Test | Open patch | Filled control |
|---|---|---|
| Boundary cycles | Outer and inner | Outer only |
| Depth at (0, 0) | `null` | 0 |
| Depth at (1.5, 0) | 0 | 0 |

Treat zero as a valid hit. Run this test on the front patch alone, because on a full head a ray through the opening may hit the skull behind it. For a recessed socket, inspect depth and use the wall adjacency check.

For non-convex eyelid margins, `base/fit/paired_eye_rails.py` (`visible_edge_samples`, `station_ring`, `make_layers`) traces observed margins while skipping unknown columns and resamples paired 3D rails between matching anchors. `make_layers` preserves tangential offsets and applies a caller-specified minimum wall clearance only at selected stations.

## Ocular depth and blink QA

A local eyelid fix can improve frontal appearance while causing oblique gaps, closed-eye light leaks, or lash-to-skin crossings. To catch these:

1. **Check visibility numerically & visually**: On an upright orthographic camera (`+Z` forward, yaw `theta`), screen right is `u = x cos(theta) - z sin(theta)` and depth is `d = x sin(theta) + z cos(theta)` (use the full camera basis for perspective/tilted cameras). Compare rendered semantic IDs against actual triangle depth to spot hidden-wall leaks or backface culling mismatches.
2. **Propagate cage edits cleanly**: When fixing orbital shape on a coarse cage, propagate through the subdivision stencil while protecting non-orbital boundaries and checking mirrored indexing.
3. **Measure both shape and exposure**: Inspect front, oblique, profile, and rear-oblique views (with hair off and on), checking inner/outer corners, iris position, sclera wedge, temple silhouette, and lash contacts.
4. **Test full blink & coupled expressions**: Sample open, mid-blink, fully closed, and reopening poses on both sides (sampling more densely near lid contact), plus coupled smile/jaw motions. For initial eye diagnostics, drive at least 19 discrete blink weights through the actual `AnimationMixer` controls. Check for corneal light leaks at full closure and run `base/qa/strict_crossing_gate.py` (`cross_exact`) for lid/globe, lash/lid, and lash/skin intersections. Report the triangle-crossing IDs that are new or resolved relative to the baseline, even when the total count stays the same.

## Hair and layered strips

Work over a fitted bare head: define the cap boundary, part, and ear exposure; build the close cap/underlayer before major outer masses, then fringe, side locks, rear overlaps, and small accents. (The same layered pattern transfers to feathers, leaves, and plated skirts.)

- **Track each lock cleanly**: Give each lock a stable ID, layer order, root footprint, emergence tangent, left/right rails (or centerline + width/thickness profile), twist, and tip tangent. Record the root on its support surface as a triangle ID, barycentric coordinates, and a signed offset per root edge. Also note neighboring locks, over/under order at named crossings, observed views, and occluded intervals. Re-anchor roots whenever the support topology changes.
- **Sweep smooth sections**: Parameterize paired rails by arc length (adding extra stations at tight turns). For row `s`, `C = (L + R)/2`, `W = (R - L)/2`, sweeping `C + W cos(theta) + N h(s) sin(theta)` using a rotation-minimizing frame (RMF) along the centerline to prevent frame flips. Apply roll once, either in the rails or on the section. For flat-backed thin crescent locks with a single pointed tip, see [`base/neutral-study/tapered-lock.md`](../../../base/neutral-study/tapered-lock.md). The repaired legacy [`strand`](../../../base/neutral-study/legacy-strand.md) uses the same transported frame and turns an explicit zero width into a true apex: the old straight X example had 1,024 degenerate triangles, and the fixed GLB has none. Preserve legacy positive-width UV and section compatibility.
- **Clean roots and tips**: Seat roots under the cap or along the intended seam with a smooth tangential exit. Terminate pointed solid locks at **one** apex vertex connected to the last positive-area ring rather than collapsing a quad ring into degenerate zero-area triangles.
- **Coordinated multi-layer edits**: When adjusting an outer hair silhouette, consider applying one shared smooth rest-space map across affected inner/outer layers (`base/neutral-study/rest-coordinate-map.md`) or coupled smooth clearance controls (`base/neutral-study/continuous-cross-layer-clearance.md`) instead of pointwise ring clipping that creates kinks.
- **Check hair in motion**: Keep roots anchored and inspect lag, return swing, settling back to the rest pose, and collisions.
- **Inspect layers incrementally**: Review cap alone, each layer alone, cumulative assembly, and root/mid/tip cross-sections. Check attachment, gaps at the part, twist flips, underside visibility, ear exposure, and crossing order; add highlights and ink last.

## Bodies, hands, garments, and props (future phases)

- **Trunk & bends**: Block neck, shoulders, ribs, waist, pelvis, and limb sections before refining. Open lateral patches for the arms, redirect shoulder rows over the deltoid into the armpit, and bridge the pelvis between the two thigh roots. Place support loops on both sides of flexion axes (more room to stretch outside, compress inside) and test bind, half-bend, and full-bend cross-sections (plus combined shoulder+elbow, hip+knee, wrist twist) before compensating with corrective weights.
- **Hands & feet**: Arch the palm, stagger finger webs, and branch the thumb on an opposition axis. Add local support loops around the MCP, PIP, and DIP joints and carry the thumb-web edge flow continuously into the palm. Test spread, partial curl, and fist for webbing stretch and knuckle collapse. For feet, shape heel/arch/ball/toe box and check stance contact and ankle flexion.
- **Garments**: Offset panels along smooth support normals with designed ease, and check concavities for crossed offsets. Bridge inner/outer rims at visible hems/cuffs/collars, cut real openings where straps thread through, and verify weights and penetrations in raised-arm, crouch, and turn poses. Separate shoe sole, upper, tongue, and crossing laces when they affect silhouette or contact. Inspect UV distortion and texel scale on a bent sleeve with a checker texture.
- **Props (hinges & cables)**: For hinged housings, verify wall thickness and pivot-to-bore alignment. Sweep from closed to open, sample more densely near the closest approach, and repeat in reverse. After export, recheck the axis, aperture, and swept volume. For cables/handles, use RMF sweeps and check tightest-bend flattening or self-intersection.

See [Cube to Sorin study notes](cube-to-sorin.md) for a timecoded breakdown of a real anime character modeling progression.
