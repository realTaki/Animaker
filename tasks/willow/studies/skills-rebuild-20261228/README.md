# Willow — independent full-character reconstruction (December 28)

**Result: actual editable static-character prototype, not artistic or motion acceptance.**

A new 43,754-triangle native GLB (99 independently named meshes, 19 joints, 33 hair leaves, one native four-second exploratory clip) was built from the designer/AI Willow concept, primary four-view sheet, bald turntable and hair reference. The old canonical 326,632-triangle GLB was loaded only for comparison. No old role mesh geometry, rig or textures were copied. The first full reloadable candidate took 7 min 10 s; final geometry took 11 min 48 s; final same-camera stock capture took 13 min 28 s; final source/old/new visual board was ready after 14 min 31 s.

## Actual result

| Metric | Previous canonical model | New candidate |
|---|---:|---:|
| Native triangles | 326,632 | 43,754 |
| Mean primary-sheet silhouette IoU | 0.7223 | 0.7686 |
| Mean symmetric contour error (240×400 actual tile px) | 7.323 | 5.846 |
| Primitive count | 215 | 99 |
| Native animation | 13 clips | 1 exploratory body/head clip |

The four views have fixed approximate angles and a single source-only similarity alignment per panel, using crown, stance axis and shoe ground. The same registration is used for both arms. Front/oblique/rear IoU improved; profile IoU was effectively unchanged (0.65265→0.65239). This is descriptive agreement with a generated design sheet, not true 3D or blind identity accuracy. The new model looks more like the source proportionally and the actual painted face is closer frontally; the hair remains too planar, the side/rear curls lack source volume and negative-space structure, and the clothes lack the source's soft folds, cuff tailoring and painted accents. The face has real traced static optical patches and a mouth pocket, not a complete facial rig.

![Source, prior canonical role and new independently authored character, actual ordinary load.](output/actual-user-board.jpg)

[Full actual source / previous / new colour, clay, visible native wire and contour board](output/actual-reference-comparison.jpg).

## Build and correction sequence

1. Exact Willow designer/AI inputs: primary four-view, concept, eight-view hair and source movie. Inspect the full-body and head rotations, derive rest proportions from front and side. Start with the previously measured image-space Willow source annotations in Q2/e17 and Q2/e14 (not prior model geometry): independently inspect the ruler check and original source imagery. Their reuse saves annotation effort, so this is not a blind beginner-read test. Execute current film_head.py, yielding a new 11,846-triangle physical head from 29 of 141 trusted-angle observations on the 231-frame bald turn. Registered ear-excluded horizontal row residual 0.17% of head height, zero measured strict crossings/folds; rear pigment approximate. The snap preview failed in the unprivileged subprocess despite a valid head, so later actual views use isolated stock Chromium under the existing authorized PHX environment.
2. Execute generic ears_from_pictures.py against two actual source crops and Q2/e14's original image marks. The real selected head grows 2,344 triangles with zero measured topology/self-crossing/fold regressions; the drawn ear pigment positioning was 2.8% ear height forward, slightly beyond the 2.5% check. Source traces reused; output actual newly generated head with real ears.
3. Author original rest-form dimensions in metres using the primary body sheet and concept. Distinct torso, corset, gathered ivory neckline, shorts, exposed shoulder/leg skin, hand regions, sleeves, boot parts/cuffs, long thin closed coat panels, crossed belts and single wearer-left visual sword/scabbard. All dimensions and material values are in code/body-hair.mjs. Source alternate views drift, so the primary design's accessory side was adopted consistently. Generic taperedLockData produces 25 separate hair locks, with distinct roots, width/arc/section curves, source-derived flows and crescent cowlick. Tight ringlet guard caught actual fold reversal; straighten the offending tip while retaining the reference impression. Newly composed 40,426T A loaded by stock native viewer.
4. First genuine wire/clay/colour review showed scalp slits, stiff shallow posterior hair, a too-dark coat and overly flat neckline. One macro B made independent scalp-following underlap leaves, increased posterior flow depth and guide variation, lightened fabric and leather and shaped the neckline. B yielded 43,754T. True stock visuals improved crown coverage but exposed physical problems: 30 individual primitive self-crossing pairs, 96 wrong directed edges over the joined head/neck-to-torso seam, and 14,087 total strict pairs.
5. C is a localized structural correction at the same 43,754T without another art fit: reverse the 96 seam connector triangles by actual adjacent edge direction, replace overlapping radial crown underlaps with disjoint angular rails whose separate front/back surfaces share a specified thickness and follow the newly fitted bare skull (not ears), and simplify the two curling off-shoulder collar guides that self-intersected. Actual C direct geometry has **0 self-crossings in each of 99 primitives**, zero zero-area/over-shared/wrongly directed/fold counts per primitive. Joined head+torso has 6,927 welded V, 13,758T, exact 72-point neck interface, zero strict crossings, zero wrong directions and 96 expected eye/mouth opening edges. But full assembled strict triangle pair occurrences remain **11,475 between different primitives**, versus B 14,087; hair/hair 5,869→3,796, hair/head-torso 1,816→1,488. Some are intentional garment/attachment or hidden layered overlaps; the count includes them without exemptions. Real visible and unverified layer crossings remain a hard blocker. The strict predicate excludes coplanar/tangential and shared-index contacts.
6. Ordinary GLTFLoader decoded all 99 meshes with positions, normals, UV, skin indices and weights; native 4s clip contains five channels and moved selected world vertices up to 20.5 mm. Direct full posed arrays at 1s and 3s had max native displacement 36.814 mm. Geometry motion is real, not image swapping; only rest primitive/contact QA and sampled native position readback were run. No animated collision certification or facial expression rig yet.

## Reproduction and timing

Pinned repository base and skill at a0aff4f53d1b05ee58c7e3fa4db0fa3222424fd5, Three.js 0.179.1, Node 22.22.1, Python 3.14.4, PHX ARM64, four logical CPUs shared with other project workers. No GPU, paid model request, old role source geometry or new downloads. Ordinary final screenshots use actual GLTFLoader with WebGL SwiftShader.

Prepare an isolated scratch directory with this study's code/, source/, output/final-camera-roster.json, exact base/ snapshot and matching existing node_modules dependency set. Run:

    bash code/replay.sh /path/to/canonical/animake

Prepare validates original input hashes and regenerates source crops. Existing source observations are kept as inputs. The external head/ear helper outputs are built again rather than loaded from an earlier role. Use a local Chromium environment that permits a temporary profile. The old canonical GLB is a fixed external comparator SHA 3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751.

Exact output model SHA 633d6b50db42d0642c54d3b925ca1d341a1e6b4d6abea1cecd485e031526b35f. See output/timeline.json, output/reference-metrics.json, output/physical-qa.json, output/native-loader-receipt.json and output/assembly.json. Timed head command 100.07s, ear command 17.98s, A/B/C stock 27.13/8.49/38.13s, B/C physical gates 41.93/41.18s. Their total 274.91s is a sum of measured command wall durations, not critical path or CPU time; some overlap. Source reading, agent authoring, environment waiting, manual visual review and queue overhead were not separately instrumented. Review happened immediately after first native capture but end time was not independently timestamped.

## What the current skills helped and where they still fail

Current film-head + source tracing helpers and fixed eye/mouth apertures are directly useful as a fast initial head. Direction/confidence tracking and fixed ruler checks prevented treating ear, collar and eye silhouettes as reliable hidden shape. Generic ear creation, source-shaped pigment and independent native opening checks eliminated much hand-built anatomy work. RMF hair tool detected an invalid returning tip before export and gives a real per-piece editable section contract; it does not determine root coverage, surface layering or source-aligned long-hair shapes. The joint correction repaired a real winding defect that visual preview missed. Multi-angle renders and strict pair IDs are necessary because better silhouettes hide defects.

A subsequent meaningful pass should start from source-traced paired rails with shared scalp coverage and explicit depth ordering for each free curl, retaining the confirmed front optical anchor and coherent head/neck seam. Source shaping of coat folds and cuffs and a true native globe/lid/jaw rig should be separate stages. No production role promotion is claimed.


## Canonical WIP archive

Canonical study includes exactly one final `output/willow-rebuilt.glb`; exact original raw stock atlas remains external by SHA, actual registered source/old/new and full clay/wire boards retained. Materialize the exact shared `base/` Git tree at the locked source commit only into an isolated replay directory; never duplicate it into this role study. Reproduction uses external previous GLB of the given SHA in the renderer environment. [Independent actual peer review](independent-qa.json), [original handoff and archive lineage](archive-lineage.json), [single current workflow reader](experiment.ipynb). The real candidate remains a research/practice WIP and does not replace any production role.


## One budget-reduction follow-up (rejected)

Entire head and actual rig preserved, all 33 hair guide controls unchanged except density. All four silhouettes pass (minimum .99085); raw strict witnesses 11,475→9,473, yet nine new actual named pair identities (two lost; net +7), including seven crown underlaps against head and two hair–hair, fail nonregression. Actual author generation .45 s and inclusive start-to-reviewed-board 276.9 s. Peer verifies new/lost contacts with alternate predicate, all four visual rows and sampled protected native positions; not swept collision certification or exhaustive rerun of every rest pair.

See the appended [single current practice reader](experiment.ipynb), [independent peer receipt](budget-reduction/independent-qa.json) and [actual same-camera comparison](budget-reduction/output/budget-comparison.jpg). Prior source and original WIP GLB unchanged. The rejected candidate and full raw captures remain external by exact hashes in [archive lineage](budget-reduction/archive-lineage.json).
