# Q9/e41 — exact native sparse morph storage

**Conditional result: both tested original roles pass 6/6.** Can an exact, standard glTF sparse accessor reduce an existing authored morph payload without changing the actual geometry, animation or appearance?

A is the unmodified native user-owned Pilot R212 or Willow R49 (source hashes in the protocol). B is a compact full GLB repack, not an append-only duplicate. Only dedicated original dense Float32 VEC3 target accessors with a source-qualified sole raw bufferView are eligible. Keep a row whenever any raw IEEE Float32 component bit is nonzero; this also retains negative zero if present. No numerical cutoff: 256 B is a minimum byte saving per eligible target, not a morph-value tolerance. Copy all other original view bytes, including unused views, embedded images and native original index/skin/animation data; remap recognized references only. All original accessor IDs and semantic metadata remain exact. A truly all-positive-zero array may omit its bufferView without supplying a zero-count sparse block (standard [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)). Reject unsupported schema or binary layout.

| Actual measured metric | Pilot | Willow |
|---|---:|---:|
| Selected target arrays | 2 / 56 | 14 / 94 |
| All-zero eligible targets | 0 | 4 |
| Selected payload old → compact (byte) | 214,896 → 15,656 | 1,203,024 → 195,072 |
| Selected payload reduction | 92.71% | 83.78% |
| Whole GLB old → compact (byte) | 23,118,640 → 22,919,172 | 17,491,472 → 16,484,016 |
| Whole GLB reduction | 0.863% | 5.760% |
| All original accessor raw bit exact | 2,577 | 3,601 |
| Origin untouched view bytes exact (view count) | 2,579 | 3,587 |
| Held native expression/pose states | 6 | 17 |
| Exact original CPU posed raw vertex reads each arm | 1,075,020 | 3,111,646 |
| Native CPU P/I/N A versus B | exact | exact |
| Actual ordinary live read rows each arm | 78,288 | 317,424 |
| Actual stock world-position A/B max | 0 mm | 0 mm |
| All actual original stock relative target P/N arrays read | 56/56 exact | 94/94 exact |
| Paired actual ordinary + normal debug render RGBA bytes | 24/24 exact | 68/68 exact |
| Decoded stock typed morph allocation | 452,640 B unchanged | 1,457,184 B unchanged |
| Preregistered gates | 6/6 | 6/6 |

**Motion evidence.** Pilot has no authored facial weight clip in this source. Six states use original named direct controls, including one combination with original Idle_Look. Willow uses actual native original eight facial weight clips' peak and adjacent key midpoint plus neutral. Fixed source-neutral original face bbox camera, yaw 0° and 45°, consistent native materials and technical standard MeshNormalMaterial. Stock Three.js r179 loader returns every original target P/N hash exactly; ordinary native pose maximum vs independently calculated CPU <0.0001 mm. All 92 actual native image pairs match raw pixels exactly. The selected actual screenshot board preserves original visible art defects as well as appearance. This is encoding fidelity, not new facial shapes, artistry or absolute collision qualification.

**Preregistered gates.** G1 original typed accessor, unchanged view, schema/metadata and image custody; G2 bit-exact all original P/N target arrays; G3 all held CPU posed P/I and independently evaluated native posed normals exact; G4 actual ordinary target raw hashes and paired/native CPU pose (≤0.00001 and ≤0.05 mm); G5 exact actual paired RGBA; G6 ≥50% selected payload reduction plus smaller true full GLB. Protocol and all fitting-free implementation and candidates locked before actual held evaluation.

**Timing not speed evidence.** One exact deterministic repack took 0.31/0.37 s. Sequential loader parse A/B 166.9/119.3 ms (Pilot) and 129.6/119.6 ms (Willow); complete stock readback/render A/B 5.96/5.79 s and 13.93/21.59 s, respectively. The browser reconstructs the dense morph typed buffers. No general loader speed, runtime/GPU allocation or download timing claim. No general reader support or default exporter change; only exact source-qualified schema and current stock runtime.

The retained *actual* prior Q9/e34 sparse native loader capability readback gave 320/320 position and normal arrays exact, but validation of the two target roles is independent of that capability check. Original target source references and all private binary hashes remain in source custody. Candidate raw GLBs, bundled dependencies and captured raw native arrays are not distributed in this source-only study.

Read the single executed reader notebook, exact protocol, source/stock/CPU receipts, and archive-scope.md.
