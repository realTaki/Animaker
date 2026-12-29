# Q10/e9 — Accurate native hair-to-face hard cast-shadow bias

**Strict 6/7 reject, with a strong locally useful receiver-plane correction.** Same actual frozen native Willow and Pilot, same geometry, visible original skin material, fixed 256² hard directional map, same light and actual native poses. Only the receiver test changes: A fixed half-texel depth offset, B same residual offset plus bounded local visible receiver-plane depth at the sampled texel center. No mesh, rig, texture or source artist redesign. The full comparison is a known-model rendering diagnostic, not RGB-only reconstruction, all-engine equivalence, soft shadows or artistic acceptance.

Preheld qualification was actual: OPAQUE native 215/34 owners; true independent actual source-camera skin alignment99.9765%/99.9930%, known physical hair-owned shadow4356/6877, lit30493/28727. 36/36 independent 3D brute source rays each role exact to accelerated continuous ray. No A/B scoring in qualification. Frozen held14 actual cases (7 each incl camera azimuth/elevation/zoom/light, Willow native blink & smile, Pilot authored blink morph & real Idle_Look). Held camera alignment ≥99.97359%, minimum actual Gbuffer normal dot p05 .99998594; all502 independent brute witnesses agree exact source visibility/owner within specified depth tolerance. All 351,827 eligible actual camera skin pixels scored. B uses actual visible Gbuffer position/normal, NOT direct reference truth. True shadow = other actual source facet along same light ray>.05mm. Highest blocker class hair counted separately. Map/caster semantics two-sided opaque geometry, original material side for native camera; no claim to be stock Three shadowSide behavior.

| Pooled actual held | A | B |
| --- | ---: | ---: |
| True positive | 42,788 | 42,692 |
| False shadow (acne / boundary) | 31,101 | 2,727 |
| False-negative leakage | 1,860 | 1,956 |
| All recall | 95.834% | 95.619% |
| Precision | 57.908% | 93.996% |
| Shadow IoU | .564866 | .901150 |
| Hair-owned shadow recall (40,792 true) | 96.173% | 95.987% |
| True hair leak | 1,561 | 1,637 |
| Symmetric boundary P95 (fine pixels) | 86.331 | 5.831 |
| Median CPU per-case bias classification | 1.595 ms | 2.678 ms |

Both actual roles benefit: Willow false shadow 16,591→1,244 (−92.502%), precision54.316→94.054%, hair recall96.013→95.827%, boundary P95 92.975→5.0 fine px. Pilot false shadow14,510→1,483 (−89.779%), precision61.381→93.946%, hair recall96.290→96.104%, boundary72.007→6.0. Pooled false count down91.232%, +76 net hair leakage (−.1863 percentage points recall, inside declared tolerance). Both A/B use one actual native 256² map, fixed head scale, same caster and receiver source. G1 actual native alignment/independent direct rays, G2 ≥30% pooled false-shadow reduction and no role worse, G3 hair recall noninferiority, G4 ≥90% per-role and pooled recall/precision, G5 all-shadow recall noninferiority, G7 exact native source RGB outside shadow/ambient inside pass. **G6 rejects**: 5.831 fine px > locked 5 threshold, despite large reduction (Willow5/Pilot6). Some individual B boundaries exceed5 (actual Willow static oblique17.189 fine px). Therefore no overall pass; source-specific hard-shadow proxy only.

Actual native screenshots: A creates clearly visible repetitive scan-like false self-shadow bands on Willow's cheek/chin and on Pilot's face; B largely removes them, retains actual fringe shadow, agrees visibly much more closely with direct source-ray reference. The fixed native shadow boundary and qualified receiver domain still leave thin visible unshadowed bands/steps near the fringe and neck; representation and artistic preference are not solved. The two display inputs are actual identical native shader/material ordinary and ambient-only RGB; the result chooses ambient-only where the qualified skin mask predicts blocked direct light, not an invented recolor or a full-scene lighting implementation. Both A/B bodies/eyes stay original.

Actual runtime separately measured: 14 native ordinary+ambient+Gbuffer RGB capture 40.933s, total native raw pose preparation1.488s and fixed raster + full continuous source ray evaluator2.957s, classification1.595→2.678ms median (1.68×). Map + ray time is a combined measurement, not map-only timing. Do not interpret CPU diagnostic timings as engine graphics frame rate.

## Reproducibility and optional function
Actual locked source code `shadow_bias.py` already contains exact standalone A/B operators; separate raw frozen `helper-replay.py` confirms 28/28 native A/B masks exact zero XOR, no new rendering or truth-dependent change. This is a **scoped optional heuristic** for qualified hard directional maps, not production adoption.

Use exact original native user-owned GLBs and prior qualified rest Gbuffers named in source receipts. Their raw geometry, arrays, maps, renderer buffers and native masks remain private. The source-only handoff has exact SHA receipts. Original project source-tree aceef6bb54a010c5717de9c95ebca8dd5ac88809 and `base/qa/posed_glb.py`, `topology_gate.py` pinned in source-lock; PHX existing Node22.22.1, Three0.179.1, esbuild0.28.2, Python3.14.4, g++. Rebuild (both actual commands reproduced byte-exact original derived objects):
```sh
g++ -O3 -std=c++17 raster.cpp -o raster
node_modules/.bin/esbuild gbuffer-viewer.mjs --bundle --format=iife --outfile=gbuffer.bundle.js
```
Compiled executable and vendored dependency bundle are deterministic derived build outputs omitted from source-only handoff. Check hashes against original prereg. Then in a fresh isolated directory with exact sources and runtime: `qualify.py` uses actual prior rest receipt/Gbuffers; `capture-gbuffers.py config-held.json held-render` captures one native held roster; `evaluate.py` refuses existing outputs, uses immutable locks, generates actual physical metrics and diagnostic frames. Archived result was run once, no postheld retuning, and helper replay only verifies frozen masks. Actual board error-selection title only was clarified after viewing, preserving original image hash privately, no change to underlying actual render/metric values.
