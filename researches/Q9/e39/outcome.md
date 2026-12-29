# Q9/e39 — Native animation key budgets, actual role evidence
**Strict reject, 5/8.** Selecting native keys by largest current source interpolation residual is highly effective on the burst-and-rest Willow animation, but it does not provide a shared production-quality key reduction policy for these two actual clips. Every stored selected key and nonselected geometry, rig, UV, skin, clip and morph payload remains exact. The method preserves authored timing endpoints; it does not reconstruct or capture motion.

| Actual held metric | Willow A→B | Pilot A→B |
|---|---:|---:|
| Whole native world P95 (mm) | 1.954277 → 0.003484 | 0.517970 → 0.644705 |
| Local world max (mm) | 16.287654 → 0.450660 | 2.406729 → 1.956435 |
| Central derivative P95 (mm/s) | 117.408220 → 0.034325 | 93.331202 → 86.873381 |
| Max native rotation error (deg) | 6.105322 → 0.064840 | 0.278588 → 0.206042 |
| Max native translation error (mm) | 1.694013 → 0 | 0.092489 → 0.138949 |
| Newly strict-crossing exact original face-pair occurrences | 75 → 8 | 4 → 11 |

Willow 108 channels, 151→76 raw keys/channel; selected binary streams 325,556→163,856 bytes (49.67% reduction). Pilot 47 channels, 85→43; 79,560→40,248 bytes (49.41%). Full native GLB shrinks only 0.917% (Willow) and 0.172% (Pilot). A and B payload counts exactly match, small JSON numeric lengths differ. Genuine prior source has 3,692/1,408 strict pair occurrences in the sampled selected contact domains. B new crossings: Willow sleeve/mantle 1+7 at source subframes 6 and 10; Pilot coat/legs 2+9 at 2 and 6. This does not imply those parts are generally collision-free or that tiny RMS is enough. Source exact inherited pairs are kept separate. Real geometry and original triangle IDs do not change. Pilot motion is phase-rich and has less idle time; per-channel angular/translation residual prioritization does not guarantee coherent posed-world or velocity quality for its overlapping channels. This is a plausible mechanism, not an isolated causal study of phase distributions.

24 actual native ordinary source/A/B images and independent same-vertex world readback from Three r179 GLTFLoader; worst direct-native parity 0.000152mm, B minimum silhouette IoU 0.99835 and maximum foreground-union MAE 0.604/255. Two Willow B frames are exact in both ordinary color and owner pixels. The visual differences are subtle; true deformation/contact matters. Four images per role are a fixed subset of twelve new between-key subframes, not exhaustive motion review.

G2 fails Pilot held comparison (and part P95 regression 0.126915mm); G4 fails Pilot absolute velocity; G6 fails both original state-pair identity gates. G1, G3, G5, G7, G8 pass. No production promotion or further selector variation in this comparison. No external model, synthetic input, or hidden truth fitting.

Replay from supplied authorized exact source paths in PHX, same SHA and dependency pins; build bundle with pinned three/esbuild: esbuild viewer.mjs --bundle --platform=browser --format=iife --outfile=viewer.bundle.js. Original prereg/evaluator and source lock retained. Capture receipt uses native case ID keys without '.npz'; one approved reader-only derivative evaluate-readback.py checks 24 distinct one-to-one keys and fixes the dictionary lookup before first score. All metrics and gates remain exact. Presentation-only font correction uses actual native installed Liberation Sans; no render/frame/score change. Original private GLBs, direct native posed arrays and contact face ID arrays remain on PHX for authorized independent audit; do not package them in source archive.
