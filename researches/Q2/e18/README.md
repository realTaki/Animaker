# Q2/e18 — Qualifying CC0 head and kemomimi donor architectures

**Disposition: mixed, observational source qualification.** The sources establish concrete reusable architecture candidates, not an accepted transplant, role fit, deformable kit, benchmark win, or artistic model. No fitted candidate was created. Unlike [Q2/e6](../e6/experiment.ipynb), this study compares the actual authoring representations of independently published donor assets, their skull completeness, real controls and component interfaces. Use the single [executed reader](experiment.ipynb) for the results, visuals and readback.

## Source and method

The author catalogs explicitly identify [Akane](https://booth.pm/ja/items/8861598) by 山野重工赤山派閥独立支部, [Sick](https://booth.pm/ja/items/8664885) by MITUBA (@MITUBASINA), [SiroinoSotai](https://booth.pm/ja/items/8268676) by Siroino Works, and [GirlA kemomimi](https://hub.vroid.com/en/characters/5271108759876567944/models/6364672505953706157) by Kutsushita as [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) sources. The BOOTH terms explicitly exclude referenced third-party SDK/shaders. The GirlA VRM 0.0 metadata uses `Other`, with its embedded permission link granting modification, redistribution and commercial use; the creator catalog explicitly declares CC0. Acquisition remains via the creator's normal authorized download flow. No original mesh, source texture, proprietary reference, commercial package, or upstream dependency is redistributed here.

Fixed original inputs and exact archive SHA/bytes, native member SHA, original script and output locks, shared helper pins and source URLs are in [source provenance](receipts/source-provenance.json). The binary FBX reader decodes positions, indexed polygons, corner UVs/normals, skin clusters and sparse native morphs; the Blender file inspector reads authored SDNA mesh/shape structure without running Blender; GirlA is decomposed using the existing CPU GLB skin reader. Compare actual connected skin, ocular/oral/ear components, border counts, native morph support, weight and joint attachment, then render ordinary clay and visible wire from each exact source. Morphs count as nonzero when any vertex displacement norm exceeds 1e−8 m; the viewer charts show selected true stored deltas at 100%, not a full pose simulation. GirlA additionally checks two actual 25° native joint turns and the graph around its tail. Triangle counts are raw authoring or native file counts, not marketed optimizer counts. Connectivity is measured at raw-index and/or stated positional weld tolerance; it does not certify collision-free assemblies. These are descriptive qualification dimensions, not a preregistered comparative numerical pass/fail threshold.

## Results

| Descriptor | Akane PC 1.1 patched | Sick 1.1 | GirlA kemomimi |
|---|---:|---:|---:|
| Native head/face geometry | 4,077 V / 6,754 T | 10,286 V / 18,234 T | 3,054 T |
| Largest skin shell | 1,079 V / 2,128 T | 1,695 V / 3,306 T | 1,307 welded V / 2,510 T |
| Authored shell | 1,064 quads | 1,570 quads + 166 tris | Native triangulated |
| Measured skin boundaries | 28 neck edges only | 36 neck + 48 posterior edges | 112 edges, including rear 70 and collar 30 |
| Head/face component count | 63 raw | 69 raw | 18 welded |
| Native head morphs / nonzero / moving skin | 267 / 251 / 149 | 450 / 433 / 241 | 0 / 0 / 0 |

Akane's complete cranial shell and economical native all-quad skin make it a promising starting architecture, but its head is not a clean out-of-the-box rig: the source head has 12 zero-area triangles, two non-manifold edges at the 0.1 µm positional weld, and maximum skin-weight sum discrepancy 2.98% (the main shell has no zero-area triangles). Sick's native head has two zero-area triangles, including the main shell, and the rear opening cannot provide a verified full skull. Both have real recessed eyelid/oral cavities in the skin and independent optics/dental/tongue/ear pieces, not complete through-open eye or lip perimeter loops. The ear shells are 336 T each (closed) and 974 T each (30 open edges apiece), respectively. Some alternative optics and their planes are buried or depth-stacked: raw component counts are not recommendations for final assembly. The actual native/geometric corner-normal difference median/p95 is 8.13°/42.06° for Akane and 28.28°/139.60° for Sick. These normal differences, separately from geometric form, help explain the disparate clay appearance.

Sick contains independently authored contour, jaw, nasal, eye, lip and ear controls; selected contour/jaw channels move 225–758 skin vertices by up to about 3.6 mm, and nasal up/down move 107/153 skin vertices up to 5.29/4.47 mm. Akane has usable blink, eye-size/height, mouth, ear and independent optical controls but not Sick's comprehensive contour/jaw controls. These are artist-authored shape deltas, not a fitted statistical/bijective parametric family. Akane's source PC mesh, topology, corner UV and all shape deltas are equal before/after the 1.1 patch; the 1.0 Blend distinguishes Basis from the 267 channels. Its baked VRM has 48,135 T and 115 primitive-sum targets, so prefer the source authoring format when studying editable fields.

The common Siroino PC body has a 12-edge neck ring; Akane's native body has 14 extra vertices and 28 extra triangles but still a 12-edge ring, while Sick matches the base indices and body geometry to ~0.1 µm after axis/translation roundoff. Head rings have 28 and 36 edges, with centers 43.68/30.38 mm below the body ring. These are overlapping source assemblies, not directly welded or interchangeable interfaces.

GirlA's whole native VRM contains 14,423 T and three skinned meshes. Its face lacks the hidden posterior skull, ordinary separately identifiable human ears, and clean complete independent eye/mouth perimeter rings. The separate cat ears contain 2×392 T outer shells and 2×741 T fur/lining (2,266 T total; 65.4% fur detail). The tail is an actual closed, oriented Euler-2 tube: 162 welded V, 480 edges, 320 T, two cap poles, 16 interior rings with 10 vertices per ring; centerline length 0.467 m, measured ring radii 8.11–13.62 mm. All cat ears and crown tuft are weighted entirely to Head; tail to Hips. Both native 25° turns preserve the tail's pair-edge lengths to floating-point precision, the head turn leaves tail unchanged. Although the source has 58 skin joints and 17 expression names, there are zero shape targets, zero real expression bindings, no animations, and zero active spring chains or colliders.

## Implications and next actual comparison

Consider a compact continuous complete skin carrier as the starting point; build independent contour/jaw/nose/cheek/eye-neck controls on one declared correspondence and transfer morphs as `F(P + delta) - F(P)` with recalculated affected normals. Qualify body/head joins by the observed ring geometry, native skin normalization, head-turn/blink/mouth poses and physical/contact gates. Compare merged/cut semantic regions using [Q2/e13](../e13/experiment.ipynb), [e15](../e15/experiment.ipynb), [e16](../e16/experiment.ipynb), [Q4/e5](../../Q4/e5/experiment.ipynb), and [Q9/e5](../../Q9/e5/experiment.ipynb) as related prior evidence. For cat ears, compare a separate outer shell plus a small fur/lining allocation; for tails, an editable guide and tapered section tube with a separate root plus a planned bend chain are reasonable hypotheses. Validate source/held multi-angle envelope, attachment and actual native dynamic/pose/contact behavior in a later controlled experiment. Current evidence verifies the source rigid attachments only. It does not establish transferred expression quality, a fitted head, complete anatomy, dynamic ears/tails, or a preferred triangle budget.

## Reproduction

Use the repository's Python/NumPy/SciPy/Pillow environment (exact tested versions in [requirements](requirements.txt)); the [one notebook](experiment.ipynb) runs aggregate readback without original downloads. Optional source replay requires user-acquired exact originals, source lock and the pinned shared QA helper checkout; no Blender/Unity execution, network fetch, fitted mesh creation, or raw export is used.

```bash
python researches/Q2/e18/replay.py --inputs /your/local/cc0-downloads --out /your/new/audit-output --check-only
python researches/Q2/e18/replay.py --inputs /your/local/cc0-downloads --out /your/new/audit-output
```

The replay uses read-only per-file links to the exact five original inputs. It writes scalar JSON and the actual source geometry inspection boards into the new output directory, comparing historical output bytes. The original code is retained except explicit output-root / shared QA import-path adapters (lineage pinned). The legacy parser's standalone extraction entry is not called. The source-safe aggregates and both ordinary actual boards can be read below or in the notebook; no other source output is needed.

- [Akane/Sick audit](receipts/donor-source-audit.json) and [Blend metadata readback](receipts/donor-akane-blend-receipt.json)
- [GirlA audit](receipts/girla-source-audit.json)
- [Actual Akane/Sick source geometry and native deltas](figures/donor-actual-head-board.jpg)
- [Actual GirlA head/ear/tail geometry](figures/girla-actual-topology.jpg)
