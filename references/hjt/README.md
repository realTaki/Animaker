# HJT mature-anime geometry research references

Metadata and separately AI-generated reference sheets for independently reproducible private technical study
of a published game model. Initial sample: **Lumine (Default), HJT Genshin
Impact asset ID 10000007**.

- [HJT model listing](https://hjtstudio.com/gi/10000007)
- [HJT Wardrobe component viewer](https://hjtstudio.com/Wardrobe/#gi)
- [HJT source/ownership attribution](https://hjtstudio.com/sources)

HJT is a third-party archive. The attribution identifies game publishers as
asset owners; an original mesh/material/texture redistribution or training
license was not established. Free download is not permission to redistribute.
Original geometry, textures, extracted normals/coordinates, game materials,
and original true-view renders are intentionally absent here. Keep private
technical observations separate from independent original-character
examination. Verify rights independently for public distribution, training,
or production use.

## Obtain and verify the precise sample

1. Open the public listing, choose Lumine / Default and its normal download
   file list. Previous direct observation showed a single mesh FBX (~1.2 MB)
   plus 5 materials and 13 textures (19 files total). Select only the FBX;
   this technical study did not need materials or textures. Follow the
   normal permitted public download flow; no game extraction, hidden
   endpoint or account evasion, or bulk scraping. If the package has
   changed, record new provenance before comparison.
2. Save outside the repo under an authorized private directory. The study's
   locally chosen filename was Lumine-default-mesh.fbx (not a verified site
   filename). Expected 1,217,168 bytes; SHA256
   4ff5fbe182b1c16824cf5f661973b6d204281eb5cef58ad83edc26baf069d254.
   Check using sha256sum and byte count before accepting.
3. Blender 4.3.2, native FBX importer, empty factory scene, no animation or
   image search, source custom normals preserved:

       bpy.ops.wm.read_factory_settings(use_empty=True)
       bpy.ops.import_scene.fbx(filepath=local_fbx, use_custom_normals=True,
                                use_anim=False, use_image_search=False)

   Use object.matrix_world @ vertex.co, mesh.calc_loop_triangles(), the
   inverse transpose world normal matrix for authored corner normals, and
   original winding. No remesh or merge of actual source data. Raw FBX
   version 7300, all polygon records triangular; total imported **14,154 V /
   17,517 T**, one armature with **122 bones**.

## Exact component selection

Only source asset ID 10000007 and mesh-object names were verified. The
following IDs 1–9 are local experimental semantic labels, NOT independent
public HJT catalog IDs. V = original referenced vertex indices, not unique
coordinate positions.

| Local ID | Original object/selection | V | T |
|---|---|---:|---:|
| 1 | Face, all triangles | 877 | 1338 |
| 2 | Face_Eye, all triangles | 1113 | 1430 |
| 3 | Brow, all triangles | 52 | 48 |
| 4 | EyeStar, all triangles (32T per world-X side) | 90 | 64 |
| 5 | Body / Hair slot, remaining islands (iris-glints) | 251 | 232 |
| 6 | Body / Body slot, neck/upper-body island | 320 | 448 |
| 7 | Body / Hair slot, main cap/fringe island | 1164 | 1702 |
| 8 | Body / Hair slot, side-lock 1 | 179 | 215 |
| 9 | Body / Hair slot, side-lock 2 | 144 | 156 |

Body's material slots: 0 Hair (2,305T), 1 Body (11,166T), 2 Dress
(1,166T). For connected-component detection only, map exactly equal
world coordinates to one graph vertex (no tolerance). Build adjacency
from triangle edges within each material slot; sort components by
descending welded vertex count, preserving initial triangle/vertex
iteration order for ties. Hair slot's largest three islands are
1702/215/156T; all remaining are 232T. Body slot's ninth island (0-based
index 8) is the 448T neck/upper shoulder group. Verify counts and visual
isolation. Retain original referenced vertices, winding and corners.

face_bare = IDs 1–6; head_hair = IDs 1–9 (4,190V/5,633T). Hair-off leaves an
**open front-facing layered face shell**, not a closed bald skull.
No invented rear skull, hidden skin, back caps, body/clothing or ornaments.
The source intentionally omits covered geometry. Closed-volume IoU is not
defined on this source.

## Calibrated camera/render recipe

Use the SAME world target/scale and pixel framing for all head variants.
+Z up, -Y front. Target = midpoint of whole head_hair world bbox.
640×640 pixels; scale = 640×0.83 / head_hair Z extent. The measured
scale for the precise source is 1459.7141683089435 px / imported world metre.
Do not recompute target/scale from a part or hair-off subset.

For yaw a and elevation e (radians):
- right = (cos(a), sin(a), 0)
- near = (sin(a)cos(e), -cos(a)cos(e), sin(e))
- up = near × right; R = [right; up; near]; t = -R@target.
- x = W/2 + scale * dot(right, point-target)
- y = H/2 - scale * dot(up, point-target)
- depth = dot(near, point-target), larger means nearer.
- Rasterize pixel centers, original single-sided face winding/backface
  culling, nearest depth and triangle ID. Preserve genuinely empty views.

Matte diagnostic lighting, not game textures/shaders:
normalized camera-relative light [-.36,.75,.78] transformed by R.
Brightness = .48 + .52*max(dot(authored normal, light),0), with
per-corner brightness interpolation. Uniform diagnostic colors; no
invented original texture or relative illumination changes in shape tests.
Render RGB, finite-depth mask, visible semantic labels (nearest original
triangle ID). Source geometry, depth, IDs and authored normal arrays
remain eval-only, not fitter inputs. Record source checksum and all cameras.

Frozen cameras in degrees (yaw,elevation):
- Six horizontal: (0,0),(45,0),(90,0),(-45,0),(-90,0),(180,0).
- Six mixed: (0,25),(45,-25),(90,25),(180,-25),(-90,25),(-45,-25).
- Ten held yaw: ±22.5,±67.5,±112.5,±157.5,±30 at elevation 0.
- Held elevation: (22.5,-15).
- Dense known-3D sequence: -90 to 90 step 5°, excluding ±30 held angles,
  35 actual frames at elevation 0, max 10° jump. Endpoint images must
  match previous known-camera render exactly.
- Isolated EyeStar: 0,±45,±90 primary; ±15,±25,±60 sensitivity; original
  11 held cameras unchanged. Independently hide all other surfaces and
  isolate each world-X instance. Opposite side at ±90 and all four rear
  yaw angles correctly empty; report absence false positives separately.

Dedicated side-lock fit uses frame/height estimated ONLY from four
cardinal input masks, not source coordinates. See experiments.md and
manifest.json for aggregate receipts; never use true held geometry to seed
the candidate.

## AI-expanded observations

The [generated/ directory](generated/README.md) and its [manifest](generated/manifest.json) are distinct. Requested yaw/elevation represent
nominal conditions only: AI views can drift, alter anatomy/framing/light,
invent absent skull or change hair. Record generator, input checksum,
camera labels and registration uncertainty; use known-3D held geometry
for evaluation only. AI-generated data are not exact original source
views nor rights clearance. No original mesh, rendered original image,
per-vertex coordinate, normals, texture, game material or depth array
belongs in this directory.

## Thin-feature inverse-fit follow-ups

- [Independent thin optical patch](optical-patch-experiments.md)
- [Curved upper-eyelid crease](crease-experiment.md)
- [Negative iris-base fit and visibility limitation](iris-negative-experiment.md)
- [Interior marker ablation: improved depth, but still missing rear surface](iris-observability-followup.md)
- [Multi-axis iris domain experiment: rejected under the predeclared rear-recall gate](iris-multiaxis-identifiability-note.md)

These are aggregate observations only; all private source meshes, actual renders and fitted role-specific parameters remain outside Git.

## Hair topology and observability follow-up

- [Rejected side-lock bifurcation and cap/fringe disk fits; next observation gate](hair-reconstruction-negative-method-note.md). These controlled negative results do not establish a reusable cap generator or a successful artistic model.


## Cross-style catalogue scope

The [HJT Studio homepage](https://hjtstudio.com/) was inspected on 2026-12-27 (Edmonton local date). Nine listed game links were not marked coming soon: Genshin Impact, Honkai: Star Rail, Honkai Impact 3, Zenless Zone Zero, Wuthering Waves, Arknights: Endfield, Neverness to Everness, Punishing: Gray Raven, and AFK Journey. Five links were marked files coming soon: Girls' Frontline 2, Nexus Anima, Ananta, Silver Palace and Azur Promilia. NPC browsing was also listed; other categories were marked coming soon.

This breadth suggests a useful cross-style actual-model study opportunity if legitimate access and usage rights permit. The homepage states that the archive is fan-made and art belongs to its publishers. A listing is not verification that a particular model/file exists or is licensed for a purpose. Do not infer redistribution or training authorization, bulk-scrape, copy raw HJT meshes/textures/materials/renders into Git, or treat AI reference generation as rights clearance. Record exact source, version, actual model/component availability and rights at acquisition.
