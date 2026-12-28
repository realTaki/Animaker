# Manju actual semantic density checkpoint — 43,002 to 25,088 triangles

**One optimization arm, not a new reconstruction.** Original full-rebuild WIP SHA f0bdb9c45d722cc6333d8211ef24bb41a090a807d85f3791aae7cc9e5ddd77dc and original 88-file handoff dd6102d8 remain immutable. Reduced actual standard GLB SHA b38e7e42f39ff33cd575820591a2496b36ca117215118b37b44001ec055ca354 (1,322,220 bytes). Same actual source, cameras, artwork and native rig; no geometry refit or hidden surface deletion. Negative for promotion.

![Actual original versus reduced](comparison-compact.jpg)

## Why density matters

User's practical initial-character target is around 20k, not a quality-independent cap. Here broad hair regular tessellation is the main redundant region, not eyelashes or lips. User-provided Girls' Frontline 2 topology illustrations and limb/hand-loop guidance motivated protecting existing peri-orbital/nasolabial/lip/ear areas, jaw/neck, shoulder/clavicle support, every longitudinal flexion station at elbow/wrist/hip/knee/ankle, and hand/thumb/digit geometry. The illustrations are guidance, not exact source mesh truth. No source geometry copied from them. Existing front anatomy itself still needs repair, not just smaller triangles.

| Actual region | Original T | Reduced T | Reason |
|---|---:|---:|---|
| Head carrier + ears | 13,218 | 9,808 | Endpoint-only QEM outside protected face, ear, neck, raw UV and aperture rim |
| Eye / mouth | 960 | 960 | Exact original optical/oral supports |
| Rear hair | 7,744 | 2,368 | Exact ordered selected roots/tips/shell and width center/extrema |
| Fringe | 4,296 | 1,296 | Fewer original stations/columns; all leaves |
| Inner pink hair | 2,500 | 980 | All five underlayers, fewer ordered samples |
| Long temple hair | 1,648 | 512 | Original taper, physical root/tip and IDs |
| Six side curls | 2,280 | 1,320 | Exact 10-point crescent section/poles, fewer axial rings |
| Ahoge | 120 | 120 | Exact thin silhouette detail |
| Pleat skirt / waistband | 2,432 | 1,664 | All 24 pleats, same 96-point waist/hem cross-section |
| Exposed legs | 1,440 | 720 | All longitudinal stations and joint weights intact |
| Loafers | 1,152 | 768 | Upper/sole/strap and original profile stations; no hidden toe geometry |
| Sailor collar/back detail | 1,440 | 1,440 | Actual host contact and trim |
| Hands/digits | 1,056 | 1,056 | Exact thumb/finger and palm support |
| Blouse sleeves | 640 | 384 | Circumference only, original elbow/wrist stations |
| Main sailor blouse | 576 | 288 | Broad circumferential rows |
| Cuffs/strips | 576 | 576 | Attachment and trim |
| Neckerchief | 444 | 444 | Semantic detail |
| Neck/body skin | 288 | 288 | Exact neckline support |
| Socks bands | 192 | 96 | Same two joint-adjacent longitudinal stations |
| **Whole actual** | **43,002** | **25,088** | **41.66% fewer T; 40.0% smaller native file** |

Totals: head/optics/oral14,178→10,768T; hair18,588→6,596T (64.5% saving); body10,236→7,724T; raw vertices22,337→13,380, 85/85 semantic parts, 18/18 joint hierarchy, same native three clips/keys. Actual Q4/e5 guarded link/area/orientation QEM reused with endpoint-only exact selected source rows and native UV/skin compatibility. 1,705 legal collapses then admissible edges exhausted at 9,808 carrier T (target9,600 not forced). Lock 4,709/7,000 raw carrier vertices: 782 raw boundary vertices, all duplicate-position texture seams (616 raw vertices), front/ear/neck and incident support. 8,353 original protected triangle tuples exact; physical skin rim96 exact. Selection-map.json maps every surviving original row. All position, stored normals, UV, joint/weight and color selected rows checked exactly. All original material, node/skin/clip samples and image payload bytes exact. Compact live accessors/views only; no discarded part or transparency trick.

![Actual visible indexed wire](topology-before-after.jpg)

## Actual checks

Frozen protocol.md SHA 7a9528b41e4932b36aaf5ba9dabd9c195bde08cf7001774b14a7e4fda6d6248f. Retrospective same-view preservation, not blind reconstruction.

| Locked gate | Actual |
|---|---|
| Static old/new IoU mean≥.97, min≥.94 | **PASS** .99660 mean, .99227 min, 19 actual camera states |
| Common depth mean≤1.3mm, view-averaged p95≤4mm | **PASS** .794mm mean, avg p95 2.364mm, worst per-view p95 3.863mm |
| Full source same mean/worst IoU loss ≤.01/.02 | **PASS** .73743→.73555 mean; worst loss .00491 |
| Bare source same mean/worst loss ≤.01/.02 | **PASS** .97515→.97440; worst loss .00187 |
| 15 native sampled pose masks ≥.95/.92 mean/min | **PASS** .99296/.99242; all actual selected posed vertex rows exact, max difference 0 |
| Degenerate, overshared, wrong winding, strict self, boundary | **PASS scoped** 0→0, total open edges684, actual head96 unchanged |
| No new contacted part identity | **FAIL** rear.03 × inner-pink.01 new16 strict triangle pairs, sole new strict contacted named pair (41→42 total; no gone) |
| Visual form | Near-equivalent color/silhouette; real clay shows coarser skull, broad hair/arm planes. Existing orbital/muzzle and collar/cloth/lock artifacts persist. No art pass. |

Neutral counts: head×hair149→95, body×hair292→217, head×body299→239, hair interpanel4008→2308; sharp folds >170° 100→15. Triangle intersection counts depend on topology, not penetration volume. New part contacts fail physical nonregression even though raw count falls. No auto-promotion. The source role already fails art, and this is optimization only; do not call the resulting model beautiful or physically clean. Native clips preserve actual weighted rest positions; no missing facial motion or globe anatomy solved. Actual same source mask and pose receipts in evaluation.json; bare f140 old normalized-vs-transformed render differs by one boundary pixel only. All other original raw source-matched rendered mask pixels exact.

## Replay, timing and practical outcome

Existing PHX CPU runtime Python3.14.4 / NumPy / SciPy / OpenCV / Pillow and shared Animake QA. Start UTC20:33:24. Single bounded optimizer. Pre-export failed only on inline URI image compaction (no candidate GLB written), corrected GLB bookkeeping and reran same deterministic geometry settings. First failure4.12s; final geometry+native export4.04s, resulting GLB20:36:24. Real neutral QA24.16s (20:36:58–20:37:22); 19 static and 15 actual native pose render/eval28.21s (20:37:38–20:38:06); actual wire3.40s (20:39:15–20:39:19 after cosmetic variable name correction). Joined part identity and genuine nine pose category-contact audit20:40:20–20:43:46 (205.90s); all original pose contact counts retained. Inclusive to final measured evidence10m22s. Inefficient per-primitive direct broad-phase implementation interrupted before publishing a receipt; replaced by equivalent actual joined-category triangle pairs and native owner map with previously verified interhair identity counts. No geometry change or extra arm.

Replay in existing private source/output context with Python from same repo venv; set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Use optimize.py D O R, then original qa.py D R O/manju-semantic-reduced.glb O/qa-reduced.json; evaluate.py D O R; contact-audit.py D O R; wire-proof.py D O R; overview.py O. D is existing exact original practice directory, O this independent optimization directory, R exact authorized repo. Logs and hashes retained.

**Recommendation scoped to actual evidence:** lean authoring of hair/cloth first, preserve real source-linked and motion-critical rings. A roughly20–25k first model is plausible at this actual extent, but do not squeeze the remaining5k by demolishing the protected face. Better physical root/contact design and continuous facial anatomy are prerequisites before production simplification. The reduced file is an experimental comparison to the frozen rejected original, not a promoted role.
