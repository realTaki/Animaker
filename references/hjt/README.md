# HJT known-geometry benchmarks

Component metadata, calibrated camera recipe, and AI-generated reference sheets for known-3D stylized anime head and hair experiments. Initial benchmark sample: **Lumine (Default), Genshin Impact asset ID `10000007`** (additional benchmarks include Ningguang `10000027` and Keqing `10000042`).

- [Lumine model page](https://hjtstudio.com/gi/10000007) · [HJT Wardrobe viewer](https://hjtstudio.com/Wardrobe/#gi)

Raw `.fbx` meshes and game textures are loaded locally during experiments and kept out of Git.

## Sample verification (Lumine `10000007`)

1. Download the Lumine / Default FBX locally outside the repo (`1,217,168 bytes`, SHA-256 `4ff5fbe182b1c16824cf5f661973b6d204281eb5cef58ad83edc26baf069d254`).
2. Import with custom normals preserved (e.g., Blender 4.3.2 native FBX importer or Python binary FBX parser matching the same world transform and loop triangles):
   ```python
   bpy.ops.wm.read_factory_settings(use_empty=True)
   bpy.ops.import_scene.fbx(filepath=local_fbx, use_custom_normals=True,
                            use_anim=False, use_image_search=False)
   ```
   Imported totals: **14,154 V / 17,517 T**, 1 armature with **122 bones** (FBX v7300, all triangular).

## Semantic component breakdown (local IDs 1–9)

`V` = referenced vertex indices in each part.

| Local ID | Mesh object / material slot selection | V | T |
|---|---|---:|---:|
| 1 | `Face`, all triangles | 877 | 1338 |
| 2 | `Face_Eye`, all triangles | 1113 | 1430 |
| 3 | `Brow`, all triangles | 52 | 48 |
| 4 | `EyeStar`, all triangles (`32 T` per world-X side) | 90 | 64 |
| 5 | `Body` / Hair slot, remaining islands (iris glints) | 251 | 232 |
| 6 | `Body` / Body slot, neck/upper-body island (9th island, 0-based index 8) | 320 | 448 |
| 7 | `Body` / Hair slot, main cap/fringe island | 1164 | 1702 |
| 8 | `Body` / Hair slot, side-lock 1 | 179 | 215 |
| 9 | `Body` / Hair slot, side-lock 2 | 144 | 156 |

`Body` material slots: `0 Hair (2,305 T)`, `1 Body (11,166 T)`, `2 Dress (1,166 T)`. Connected islands are found by welding exact world coordinates within each material slot and sorting by descending welded vertex count.

- `face_bare` = IDs 1–6 (note: removing hair leaves an **open front-facing layered face shell**, not a closed bald skull; evaluate visible surfaces rather than closed volume).
- `head_hair` = IDs 1–9 (`4,190 V / 5,633 T`).

## Shared face-shell architecture across three actual models

A position-welded physical-component comparison of [Lumine](https://hjtstudio.com/gi/10000007), [Fischl](https://hjtstudio.com/gi/10000031), and [Keqing](https://hjtstudio.com/gi/10000042), in their original aligned rest coordinates. The largest connected component of each Face is the shared open skin shell; separate mouth-interior islands and the rest of the head are excluded from these counts.

| Actual source | Largest welded Face shell | Largest welded Face_Eye region |
|---|---:|---:|
| Lumine | 572 V / 1,042 T | 726 V / 1,390 T |
| Fischl | 572 V / 1,042 T | 558 V / 1,066 T |
| Keqing | 572 V / 1,042 T | 735 V / 1,380 T |

Every welded main-shell vertex has a nearest counterpart within 0.01 mm in both directions for all three pairs. Lumine/Fischl triangle incidence agrees after correspondence; Keqing uses some different diagonals (unordered incidence Jaccard 0.8185), so common positions alone do not establish equal topology. Across 3,072 area samples per direction per pair, the main-shell point-to-triangle distance P95 is at most 0.0242 mm (sampled maximum up to 0.710 mm in pairs with different triangle incidence); the wide eye-region P95 spans 1.070–2.527 mm. In rectangular normalized regions filtered to forward facets, measured physical dihedral tails are stronger around the eye belt than on the broader brow/cheek transitions. These are geometric observations from three related source assets rather than target dimensions, a universal face topology, or an authored-normal/motion comparison.

![Actual fixed neutral geometry: shared main Face shell wire overlays, separate Face_Eye wire variants, and assembled source clay views](shared-face-eye-module-comparison.jpg)

The visible edge overlays show why separating a broad binocular skin patch from a common surrounding shell is a useful architecture. Design an original family of editable base faces with shared semantic interfaces, rather than copying the observed mesh or enforcing its vertex counts. See [the modeling pattern](../../skills/design-to-3d/references/topology-and-deformation.md#production-reference-patterns). The visual board is ordinary diagnostic rendering of the original source. [HJT source attribution](https://hjtstudio.com/sources) identifies publisher-owned reference assets; no source mesh, exact coordinate data or game textures are distributed. Original aggregate receipt SHA-256: `817651cd320349841a957a2d1fdc8c302a31f7cfcb3c239381efa8a141a0988c`; analysis board SHA-256: `893a4e00cdb985118495fd0cb33f549ab2afb97c4e0b2368f4e13a9e2a2a3391`.

A complementary actual [Lumine/Barbara/Ayaka interface study](../../researches/Q2/e6/experiment.ipynb) finds a common annular overlap of 98 coincident triangles and 196 mapped edges on each paired main Face/Face_Eye source. The two 48/50-point major boundary loops have no direct one-to-one matches; each is embedded at positions in the opposite module. Prefer one original editable broad collar and explicit semantic interface in a new continuous physical assembly. The source architecture explains the shared interface, rather than setting universal target counts.

## Calibrated orthographic camera recipe

Shared world target and scale across all head variants (`+Z` up, `-Y` front):
- `target` = midpoint of whole `head_hair` world bounding box
- `640 × 640` pixels; `scale = 640 × 0.83 / head_hair_Z_extent` (`1459.7141683089435 px/m` for Lumine)
- For yaw `a` and elevation `e` (radians):
  - `right = (cos a, sin a, 0)`
  - `near = (sin a cos e, -cos a cos e, sin e)`
  - `up = near × right`, `R = [right; up; near]`, `t = -R @ target`
  - `x = W/2 + scale * dot(right, p - target)`, `y = H/2 - scale * dot(up, p - target)`, `depth = dot(near, p - target)` (larger = nearer)
- Diagnostic clay shading: camera-relative normalized light `[-0.36, 0.75, 0.78]` transformed by `R`, `brightness = 0.48 + 0.52 * max(dot(n, L), 0)`.

Standard evaluation camera sets (`(yaw, elevation)` in degrees):
- 6 horizontal: `(0,0), (45,0), (90,0), (-45,0), (-90,0), (180,0)`
- 6 mixed elevation: `(0,25), (45,-25), (90,25), (180,-25), (-90,25), (-45,-25)`
- 11 held views: `±22.5, ±67.5, ±112.5, ±157.5, ±30` at `elev 0`, plus `(22.5, -15)`
- Dense sequence: `-90°` to `90°` step `5°` excluding `±30°` (35 frames at `elev 0`)
- Isolated `EyeStar`: `0, ±45, ±90` train (`±15, ±25, ±60` sensitivity), same 11 held cameras

## AI-generated reference sheets & experiment notes

- [generated/](generated/README.md) ([manifest.json](generated/manifest.json)): AI-generated 8-view and topology reference sheets derived from the frontal clay render (angles are nominal; e.g., `head-with-hair-eight-view-ai.png` has a duplicated/flipped `315°` panel).
- [experiments.md](experiments.md): authored normals & side-lock row-fit aggregate receipts.
- Thin facial component notes: [optical patches](optical-patch-experiments.md), [eyelid crease](crease-experiment.md), [iris negative](iris-negative-experiment.md), [iris markers](iris-observability-followup.md), [iris multi-axis](iris-multiaxis-identifiability-note.md).
- Hair negative study: [hair-reconstruction-negative-method-note.md](hair-reconstruction-negative-method-note.md) (bifurcation and single-valued cap/fringe disk limits, later overcome by `Q3/e4`).

## Cross-style catalog availability

As of 2026-12-27, [HJT Studio](https://hjtstudio.com/) lists 9 active anime game catalogs (Genshin Impact, Honkai: Star Rail, Honkai Impact 3, Zenless Zone Zero, Wuthering Waves, Arknights: Endfield, Neverness to Everness, Punishing: Gray Raven, AFK Journey) plus 5 upcoming titles, providing diverse anime head/hair styles for cross-character generalization tests.
