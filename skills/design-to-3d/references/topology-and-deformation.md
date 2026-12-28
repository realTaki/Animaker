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

Think of anime hair as a composition of flowing, sculpted pieces. Work over the accepted bare head and use the reference to design where broad pieces emerge, turn, divide, overlap and taper. A visible hairstyle reads through its major surfaces and their rhythm. A hidden scalp liner can close genuine coverage gaps; the expressive silhouette and visible layering come from the pieces themselves. This pattern also suits feathers, leaves and overlapping plates.

### A practical first pass

1. **Read flow and masses from the reference.** Mark the part/crown, hairline, ear exposure, major bangs, side groups, rear curtains, characteristic bends and curls. Trace the left/right visible rails of each plausible broad piece in front, profile, and oblique views. Annotate the observed intervals and infer only the necessary continuation behind an occluder. Compare actual source viewpoints against one shared registered head.
2. **Block an editable composition.** Try roughly a dozen to twenty major broad pieces as a useful starting scale for a conventional layered anime hairstyle: for example a few broad fringe pieces, two or three side groups, and several rear overlaps. Let the design set the actual count. Work on silhouette, clear part openings, and front/side/rear depth order before splitting fine accents. Where the source calls for a very short or intentionally smooth band, a broad fitted patch may be the simpler visible piece. Use only as much concealed backing as the coverage requires.
3. **Give each piece a real shape.** A cubic Bézier centerline is a convenient authoring handle: `B(t) = (1-t)^3 P0 + 3(1-t)^2 t P1 + 3(1-t) t^2 P2 + t^3 P3`. Start/end handles set emergence/tip tangent; move the middle handles to change the arc. Use multiple joined curves with a shared tangent if a large bend needs more freedom. Store a width and thickness profile at a few meaningful stations, then smoothly interpolate by arc length. Broad flat-backed crescent or thin leaf-like cross-sections often retain the graphic anime silhouette better than round tubes. Taper a pointed lock into one real apex. Give the piece a deliberately rounded crest or ridge where the reference supports it, and a quiet smooth underside. Match broad section proportions before adding subdivisions.
4. **Assemble and inspect the layers.** Seat each root tangentially on its chosen support, overlap the rear pieces in a coherent order, then arrange side locks and fringe so the main locks define the hairline and gaps. Toggle the pieces separately; add a concealed low-detail liner only where actual viewing angles reveal unwanted scalp. Use a shared smooth rest-space edit or adjust neighboring guides together when clearance changes.
5. **Validate the actual hair.** Orbit the same neutral white/clay mesh from front, oblique, side and back under a fixed camera/lighting family; inspect the silhouette, part openings, genuine layer order, root/mid/tip sections, smoothly turning surfaces and the ear/nape relationship. Compare a clean source/model overlay and an enlarged region when the direction is uncertain. Add material color, controlled broad highlights and flow-aligned texture/ink after the shape reads in clay. Test ordinary rendered and toon-shaded views independently, then inspect motion if the design requires it.

### Reusable guide and section controls

- Give every lock a stable ID, layer, root footprint, emergence tangent, paired rails or centerline plus width/thickness, tip tangent and twist. Surface roots can use a support triangle ID, barycentric coordinates and signed edge offsets. Describe adjacent over/under relationships and which views make each interval observable; re-anchor when the support changes.
- The [`taperedLock` operator](../../../base/neutral-study/tapered-lock.md) implements cubic Bézier (or centripetal guide) sampling, rotation-minimizing transport, flat-backed crescent/elliptical sections, and real single-tip topology. Supply section widths/thicknesses rather than sculpting a tubular outline. For a custom paired-rail sweep, set `C = (L + R)/2`, `W = (R - L)/2` and sweep `C + W cos(theta) + N h(s) sin(theta)`. Use arc-length stations, local extra stations near tight turns and rotation-minimizing frames; apply roll once in the guide or section. Inspect root/mid/tip cross-sections and frame continuity. The [legacy strand compatibility entry](../../../base/neutral-study/legacy-strand.md) also provides stable transport and a true zero-width tip.
- A pointed closed crescent uses one apex vertex beyond the last positive-area ring, keeping the actual faces positive. Budget density per piece from its silhouette, width profile and motion; keep broad smooth spans economical and place more stations only where turns or shape details require them.
- Keep neighbors coordinated during larger edits. A smooth shared rest map ([operator](../../../base/neutral-study/rest-coordinate-map.md)) or [coupled cross-layer clearance](../../../base/neutral-study/continuous-cross-layer-clearance.md) can preserve attractive flowing surfaces while moving inner and outer pieces together. Inspect actual strict contacts, attachment, roots, nape/ear clearance and return swing. A smooth individual lock is only one part of a successful layered style.

## Bodies, hands, garments, and props (future phases)

- **Trunk & bends**: Block neck, shoulders, ribs, waist, pelvis, and limb sections before refining. Open lateral patches for the arms, redirect shoulder rows over the deltoid into the armpit, and bridge the pelvis between the two thigh roots. Place support loops on both sides of flexion axes (more room to stretch outside, compress inside) and test bind, half-bend, and full-bend cross-sections (plus combined shoulder+elbow, hip+knee, wrist twist) before compensating with corrective weights.
- **Hands & feet**: Arch the palm, stagger finger webs, and branch the thumb on an opposition axis. Add local support loops around the MCP, PIP, and DIP joints and carry the thumb-web edge flow continuously into the palm. Test spread, partial curl, and fist for webbing stretch and knuckle collapse. For feet, shape heel/arch/ball/toe box and check stance contact and ankle flexion.
- **Garments**: Offset panels along smooth support normals with designed ease, and check concavities for crossed offsets. Bridge inner/outer rims at visible hems/cuffs/collars, cut real openings where straps thread through, and verify weights and penetrations in raised-arm, crouch, and turn poses. Separate shoe sole, upper, tongue, and crossing laces when they affect silhouette or contact. Inspect UV distortion and texel scale on a bent sleeve with a checker texture.
- **Props (hinges & cables)**: For hinged housings, verify wall thickness and pivot-to-bore alignment. Sweep from closed to open, sample more densely near the closest approach, and repeat in reverse. After export, recheck the axis, aperture, and swept volume. For cables/handles, use RMF sweeps and check tightest-bend flattening or self-intersection.

See [Cube to Sorin study notes](cube-to-sorin.md) for a timecoded breakdown of a real anime character modeling progression.
