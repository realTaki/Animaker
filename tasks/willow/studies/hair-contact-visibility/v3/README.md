# Actual posed strict-contact visibility: Willow V3

A bounded reusable diagnostic of actual native crossing witnesses. This is not a modeling experiment or role promotion. Existing `strict_crossing_gate.cross_exact` and `morph_sweep` report true indexed crossing pairs, and `posed_glb` and `render_views.Camera/raster` supply actual native posed coordinates and frontmost owner masks. The historical Willow G11 private `visible_crossing_audit.py` extracted intersection witnesses and used a 3×3 near-depth proxy, but it did not distinguish all out-of-frame/ambiguous witnesses from covered ones or check a specific pair's frontmost owner. The new standalone `crossing_witness_visibility.py` adds only that missing physical-segment and calibrated visibility operation. No change to those existing packages or core renderer.

## Actual fixed native role

Source-known exact user-owned Willow V3 GLB `ca6abc5f821db0f68e2261af8af6cb5aa58e4eb11151455ece9674c24231c397` (previous role WIP, not art accepted), 33 hair leaves/11,276 hair T, 81 active parts/58,796 total T. The original role checkpoint and its strict reports are pinned in `result.json`. **56 named owner-pair groups contain 3,178 strict triangle pairs** (not 56 individual physical contacts). All 56 groups reproduce exact original counts, first8 local face IDs and prior centroid-height bands for rest, native `Willow_idle_turn_demo` @1 and @3s. Every pose has 3,178 recoverable finite full intersection segments, maximum world plane error <1.11e−16m. The actual crossing face identities stay exactly the same at both sampled poses. No source observation, strand or role geometry was altered, no new role fit or source-relative depth claim.

Fixed eight prior actual nominal head cameras: yaw0/45/90/135/180/225/270/315°, pitch0; orthographic target(0,1.45,0), span0.76m, 288×360, the previously recorded native owner/visible-scalp crop. All active glTF materials verified `OPAQUE`; two-sidedness follows source primitive via `posed_glb`. We reuse existing native pixel-center culling/raster/clay to verify prior exact rest owner/scalp counts and draw the new witness overlay. An analytic ray visibility witness is not necessarily a pixel-centered visible defect. The design images/video are not calibrated truth and do not identify intended depth or layer ordering. Shadows, alpha, shader-position deformation, general perspective and continuous motion are outside this implementation.

The exact contact line of each qualified strict triangle pair is obtained from inclusive edge/triangle endpoints while independently rechecking the original strict Möller–Trumbore predicate. Across each existing fixed known orthographic view, depth and 2D barycentrics on a given triangle are affine along a projected 3D segment. The new helper uses conservative 2D tile broadphase and computes the interval of each front-facing/otherwise two-sided triangle's coverage. It qualifies **covered in a supplied view** only when the whole segment is in-frame and the union of actual opaque forward-triangle intervals covers it with at least 0.25mm foreground depth, within explicit numerical tolerances (barycentric1e−9, interval1e−12). It qualifies **exposed exact-ray witness** when an interior parameter sample on an actual crossing triangle has frontmost ray depth within1e−7m, with no foreign-owner near-depth tie; exact actual tied pair-owner identities and the prioritized representative frontmost face are recorded. A subpixel sample may not have the same nearest owner as the nearby pixel-center render (descriptive comparison only). No support, incomplete segment, depth/owner ambiguity or out-of-frame does not cast a covered vote. For qualified exposed samples, nearby actual visible scalp (head/0 foremost world Y>=1.63m) within 3px is a context diagnostic, not a desired scalp threshold. The original strict gate excludes tangency/coplanar contact, shared-index neighbors etc.; this is not all-contact/swept-safety evidence.

| Native pose (same 3,178 physical face pairs) | Exposed ≥1 supplied view | Covered in all 8 supplied views | Explicit unknown | Unique exposed near actual scalp ≤3px |
|---|---:|---:|---:|---:|
| Rest | 1,184 | 1,958 | 36 | 15 |
| Idle 1s | 1,017 | 2,134 | 27 | 12 |
| Idle 3s | 1,162 | 1,974 | 42 | 18 |

Across the three sampled actual poses, 1,547 unique physical face pairs are exposed at least once; 768 exposed in each pose in at least one supplied view. 144 and 249 contact identities newly exposed (relative to rest) at Idle1 and Idle3 even though no new strict pair IDs. The remaining 1,631 not exposed in any sampled view/pose are **not** asserted covered or safe: the per-pose coverage and unknown categories remain distinct. All 3,178 are still strict physical contacts. Prior actual rest scalp counts reproduce exactly (1,286px across 8 views); actual Idle1/3 scalp1,216/1,298px. All residual unknown view cells in this particular full contact crop were depth/owner ambiguity rather than offscreen/incomplete; those alternate reasons remain explicitly supported by helper. Independent small actual check used direct world-ray plane and 3D barycentric equations over all eligible projected triangles at fixed deterministic 72 exposed probes and 24 continuous cover intervals: 96/96 pass, no extra fitting or broad evaluation.

## Use the actual regions, not just count

Actual exposed-any-pose unique pair burden: rear right inner curling lock versus viewer-left inner return 168/230; rear outer crest left versus viewer-right inner return 159/241; rear right inner curling versus right crown rear under-sweep 150/264; rear far right return versus viewer-left inner return 103/146. In these rear/side groups actual foreground owner and per-view exposed witnesses (including exact local face IDs and physical sample points) can prioritize a careful source-guided repair; priority is not proof of desired ordering. Largest visible scalp-adjacent groups across the sampled native poses: left upper side swept ribbon/left angular join 6, right rear under-sweep/right angular join 5, center-left inward edge/center sweep 4, left outer temple blade/left front seam 4, rear center crossing/posterior center 2. The original role builder has private exact per-pose projected/physical witness and local IDs. Use those to decide coherent 3D depth correction in source view; remeasure after actual geometry/pose changes. Don't apply this role's counts or parameters to another hairstyle.

## Editable helper and actual reproduction

Caller supplies the known model, active posed triangle data, owner IDs, calibrated Camera, actual opacity and sidedness policy, and specific prior qualified strict pairs. No automatic source segmentation, fitting, material inference, broad collision sweep or hidden-contact exemption. Existing fit tools are independent. Minimal optional use on the same pose in one shared coordinate frame:

```python
from posed_glb import join
from strict_crossing_gate import cross_exact
from render_views import Camera
from crossing_witness_visibility import strict_segments, OpaqueOrthographicView

points, faces, owner = join(parts)  # already posed, actual active scene
one_sided = np.array([not p.two_sided for p in parts])[owner]
# Pair IDs are strict-positive original face indices mapped into joined global IDs.
# Do not use IDs from a different pose/asset/primitive ordering.
segments, qualified, diagnostic = strict_segments(points, faces, global_face_pairs)
view = OpaqueOrthographicView(points, faces, owner, actual_camera, one_sided,
                               cover_margin_m=chosen_metric_margin)
for s, valid, pair in zip(segments, qualified, global_face_pairs):
    witness = view.report(s, pair) if valid else {'state':'unknown_segment'}
    # Aggregate by original owner pair, physical region, camera, pose.
    # Covered only under the explicit view/metric proof; unknown stays unknown.
```

The historical actual runner uses only pinned source-role inputs and existing base modules; `result.json` lists complete source and dependency hashes. All private pose/witness coordinates and native assets remain external. To reproduce, supply exact original V3 role directory containing frozen GLB/receipt hashes and a **new** private output directory with the included scripts alongside `crossing_witness_visibility.py`:

```sh
python check-willow-v3-witnesses.py "$ANIMAKE_REPO" "$ORIGINAL_V3_RUN" "$PRIVATE_RESULTS"
python summarize-pose-union.py "$PRIVATE_RESULTS"
python check-actual-ray-probes.py "$ANIMAKE_REPO" "$ORIGINAL_V3_RUN" "$PRIVATE_RESULTS"
```

Actual measured full 3-pose / 8-view run 80.94s single CPU thread; source role itself not rerendered or rebuilt. Pinned exact aggregate result, union summary, independent probe receipt and rendered local diagnostic board included; actual code module can be copied into `base/qa/` or imported as a small reference implementation after canonical review. The original native role, raw coordinates and private arrays, the prior source videos/images and other raw inputs are not included. No new experiment or production promotion.
