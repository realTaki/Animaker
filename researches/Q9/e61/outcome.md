# Q9/e61 — can native skin weights be stored at 8 or 16 bits without losing their positive support?
**Both U8 and U16: 7/7 scoped technical pass** on actual SiroinoSotai CC0 PC and Mobile bodies. This is a known-source storage precision comparison, not geometric LOD, a new weights fit, full-format validation, or a guarantee for other rigs/poses/consumers.

The [actual creator reference](https://booth.pm/ja/items/8268676) supplies two original density variants. Exact historical native GLB copies (pre-existing three invalid source-weight row repairs included in both baseline and candidate) retain all original 60 joints, 98 sparse POSITION/NORMAL morphs, 4 diagnostic native clips, 4 UV sets, material and texture bytes, original rest geometry and original physical face identities. Both source and candidates evaluated with the same genuine source-native clip data and the same native Highheels morph; diagnostic poses are not captured motion. Exact actual source IDs and two pre-candidate locks recorded in receipts. Under the [glTF standard](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#skinned-mesh-attributes), normalized integer weight rows must sum to 255 or 65535 before decoding. We use support-constrained nearest integer simplex rounding, with unchanged positive slots and original JOINTS_0. Neither precision was tuned against poses.

| Actual file | F32 source GLB | U8 full GLB saved | U16 full GLB saved | native weight stream F32 / U8 / U16 |
|---|---:|---:|---:|---:|
| PC (16,704 T) | 7,963,364 B | 117,684 B (1.4778177%) | 78,452 B (0.9851615%) | 156,912 / 39,228 / 78,456 B |
| Mobile (3,500 T) | 4,067,488 B | 27,796 B (0.6833702%) | 18,524 B (0.4554162%) | 37,072 / 9,268 / 18,536 B |

The true selected weight byte reductions are 75% and 50%, but total file reduction is much smaller because geometric, morph, texture and other source payloads remain unchanged. All non-weight raw view bytes, including all original sparse data, and all other native decoded accessors are exact. Native loaded U8/U16 typed normalized bytes and row sums match stored data exactly; the distinct baseline F32 post-load normalization also matches independently reconstructed loader arithmetic, though its loaded bytes differ from the source-file F32 bytes. 

| Worst over the seven fixed states per role | U8 | U16 |
|---|---:|---:|
| Peak raw world displacement from F32 | 0.269633 mm | 0.000980648 mm |
| Max case raw world P95 | 0.00179111 mm | 0.00000665050 mm |
| Peak directly evaluated corner normal angle | 0.158857° | 0.000699234° |
| New strict source-face pair occurrences (42 full physical checks including source) | 0 | 0 |
| New degenerate original face occurrences | 0 | 0 |
| Minimum actual native owner IoU (14 pairs) | 0.999919611 | 1.0 |
| Maximum actual common original-color MAE (8-bit units) | 0.00328228 | 0.0000802858 |

All 42 independently loaded native rendered/posed states passed direct world parity (≤0.000105mm). All 7 true source geometries distinct per role. Same-camera actual color, mask, and diagnostic mesh-normal readback retained. Complete original strict face pairs have source inheritance: PC F32 38/38/38/56/44/38/38; Mobile 10/10/10/25/20/10/15, by the locked state order. U8 lost two original PC finger-pose pair IDs and added none; U16 inherited exactly. Neither source is thereby certified physically clean. The crossing check uses proper triangle penetration and excludes shared-index neighbors, tangencies and coplanar contacts; no swept/continuous collision claim. Per-case full raw P95 can be dominated by static unaffected source points; the maximum and worst local IDs prevent hiding localized drift. 

Actual tiny positive source weights below one U8 quantum: PC 991, Mobile 255; all retained at one unit. Below one U16 quantum: PC 250, Mobile 0; all retained. Tiny PC weight as low as 1.19209e-10 is inflated by at most 0.0039215685 at U8, 0.00001525890 at U16; this is a real tradeoff, not lossless weight values. Peak slot absolute errors PC U8/U16 0.0078431353/0.0000305161, Mobile 0.0058431372/0.0000102996. Original bone IDs unchanged, integer simplex exchange-optimal among same-support allocations. Native U16 has substantially less pose perturbation; U8 achieves slightly more file savings. Both optional candidates passed this narrow scope, not a default policy or universal safe precision.

**Recommendation:** retain F32 authoritative editable source. For eligible runtime copies with exact topology/rig/morph and known standard GLB schema, normalized U16 is a lower-risk first storage option; optional U8 only after source-relative real pose/contact and ordinary consumer checks. No GPU throughput, loading speed, art or universal quantization quality claim. No production role replacement. 
