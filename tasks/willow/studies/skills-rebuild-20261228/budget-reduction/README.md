# Willow | one semantic sampling-budget arm

**Actual prototype compression: 43,754 → 30,312 triangles (−30.72%); strict rejection because nine new intersecting semantic part pairs appeared.** The result is below the requested temporary 40k ceiling but does not reach the preferred 20–25k initial budget. Both models remain WIP, not approved art or production. The independently authored original reconstruction C is immutable; D is one separate physical candidate.

![Actual same-camera source / original / reduced / contour overlays](output/budget-comparison.jpg)

## Where the budget went

| Semantic work area | Original C triangles | Reduced D triangles |
|---|---:|---:|
| Head, eyelids/optics, mouth and integrated ears | 14,118 | 14,118 |
| Hair, 33 separate named leaves | 12,236 | 6,064 |
| Upper torso including the original 72-triangle net bridge adjustment, corset chest | 1,104 | 1,104 |
| Torso detail | 1,088 | 518 |
| Hips, shorts, buckle and waist cloth | 3,088 | 1,516 |
| Legs and boots, pair | 3,704 | 1,968 |
| Arms and sleeve paths, pair | 2,968 | 2,272 |
| Hand/thumb/digit assemblies, pair | 1,424 | 1,424 |
| Coat tails, pair | 4,024 | 1,328 |
| **Total** | **43,754** | **30,312** |

A semantic inventory identifies editable broad strips, not a global face collapse. The original swept-ribbon control paths and tips remain; reduce radial/axial samples in broad hair/cloth, keep dense returning side curls/cowlick. Retain actual knee/ankle/toe station samples (all reduced leg and boot P/UV rows match original exactly), common sleeve center stations and exact digit assemblies. Preserve the entire head and physical neck bridge, explicit skin functions and actual joint/animation arrays. No new generator, old production mesh reuse, hidden-face deletion or arbitrary decimator.

## Actual same-camera evaluation

| Metric | C | D |
|---|---:|---:|
| Mean fixed-source silhouette IoU | .76864 | .76762 |
| Mean fixed-source contour error, px | 5.846 | 5.880 |
| Native primitive count | 99 | 99 |
| Native sampled maximum displacement, mm | original clip same | 36.706 |
| Whole rest strict triangle-pair witnesses | 11,475 | 9,473 |
| Distinct intersecting inter-part identities | 182 | 189 |
| Hair/head-torso strict triangle witnesses | 1,488 | 1,816 |
| Per-part measured self/degenerate/directed-edge/fold defects | 0 | 0 |

The D-versus-C silhouettes at the four identical cameras pass individually (minimum IoU .99085; mean .99272, symmetric contour .14058 px). All four fixed-source masks are within .01 IoU of C. The same source panel alignment used in C was reproduced exactly; no per-arm alignment. The actual stock WebGL visual board shows a near-identical overall outline and retained head paint, less dense wires on the coat and rear leaves, but more angular bends and seam highlights in the rear hair. The original source-specific curls and clothing tailoring remain visually missing. The source sheet has approximate poses and cameras, and is historically exposed, not independent 3D truth.

The exact new standard GLB reloads all 99 skinned meshes with 15,889 render vertices, positions/normals/UV/skin attributes, the 19-joint skeleton and original 4-second five-track clip. Twenty-nine unchanged exported primitives preserve their array values and indices; their sampled world posed positions at 0/1/3/4s are exact. Native browser readback moved 9/12 sampled vertices, up to 20.50 mm. The joined head/neck has 96 intended optical and oral boundary edges after attaching the 72-edge neck seam, zero measured internal winding/fold/self defects. The physical evaluation is at rest except sampled native posed positions. It is not swept collision certification or a quality claim about every bending joint.

**Physical gate failure matters even with a smaller raw count.** Coarser triangulation changes the number of strict triangle intersections; nine added semantic pairs (seven crown underlap leaf/head identities, two leaf/rear-flow identities) and two removed identities give net +7. Some original contacts are intentional/unclassified layering or embedded attachments. New crown/head crossings are rejected under the original frozen rule rather than reclassified after inspection. The predicate excludes coplanar/tangential and shared-index contacts. A visually close silhouette and fewer triangle witnesses therefore do not establish physical equivalence.

![Actual clay, triangulated wires, close head and native motion, original/reduced](output/budget-details.jpg)

## Reproducibility and time

This was a single fixed authored reduction, not a parameter sweep: immutable baseline C SHA `633d6b50db42d0642c54d3b925ca1d341a1e6b4d6abea1cecd485e031526b35f`; D SHA `9fecd9c7c5fb733c726370de39d6d2bf9f48c9fae9d824a5dae25f55b04bb4e8`. Preregistration and four original author/assembly/reader sources were locked before candidate export; the numerical physics script was locked before evaluation. The final presentation script implements the same predeclared visual measurements and independently reproduces original C source metrics exactly. Capture rerun wrapper was authored from the original isolated headless capture after the first actual result, and is a replay recipe (not a separate completed clean replay). Exact original and reduced GLB, actual full raw stock PNG, source-safe result logs and view boards are retained. Original derived head and scalp support are referenced by exact SHA in `output/external-baseline-inputs.json`; regenerate them from C's source package if needed.

In a fresh scratch workdir with original C study named `../animake-willow-rebuild62`, use `bash code/replay-budget.sh /path/to/canonical/animake` and existing dependencies/pinned original base. Keep the frozen evidence directory unchanged. The generic source-derived head remains C's new authored head, not old role geometry. The author ran on PHX ARM64, shared four CPUs, Node22.22.1/Three0.179.1/Python3.14.4 and stock Chromium software WebGL.

Recorded launch 20:39:23 UTC; candidate written 20:39:23.848, frozen 20:39:45, ordinary native stock render completed 20:40:52.861, physical evaluation 20:41:22.376; final board 20:43:08.363 and visual review complete 20:43:59.913. Measured command wall times: author generation .45s; stock capture 8.51s; full C&D rest physical evaluation 60.77s; fixed visual comparison .95s. Stock and physical commands overlap, other preparation/assembly and manual work were not independently timed. The 276.9s window starts at the recorded arm launch; it is not an estimate of all conceptual work or CPU usage.

The largest remaining density is the head (46.6% of D). An initial ~20k target would need a different actually validated low-density anatomical carrier, not removal of functional eye/mouth/ear geometry or arbitrary compression. Hair sampling should retain enough root curvature and explicitly test physical layer clearance; broad panels can be resampled, but this candidate shows that silhouette preservation is insufficient. Keep C unchanged pending a different source-supported art workflow. No further variant is claimed.
