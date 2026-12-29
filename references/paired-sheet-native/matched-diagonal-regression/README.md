# Optional matched physical cell diagonals for paired sheets

On thin, bending finite-ended sheets, front and back are two independently triangulated surfaces. Opposite ring traversal can choose opposing diagonals in the same physical `(t,u)` cell, producing intersecting piecewise-planar surfaces even when the sampled front/back points and continuous design are reasonable. **Optional** `closedPairedSheet(grid,{matchedDiagonals:true})` uses the same physical diagonal on both surfaces, with opposite winding (global orientation determined as previously). The caller explicitly chooses `frontU` and `backU` as precisely identical increasing rosters; the option requires regular finite end-capped rings, rejects endpoint-apex collapse, does not change a position or resample any rail, and preserves exact side boundaries/cap and count. Independent front/back rosters and endpoint-apex fans remain supported by the unchanged default. This is not a continuous-surface guarantee or a replacement for actual strict collision/topology/readback checks.

## Actual existing role evidence (not a new model)

The actual Willow practical-round2 author had already isolated V2 source-assisted authored spatial rails, constant 694 longitudinal rows and 11,808 triangles across 33 closed physical leaves. Our independent code replay preserves exact original V2 default and exact matched V2 fixed-row diagnostic P/I/rail/volume across all 33. Same physical control rows and source-derived depth/height, different across-u sampling for the first change. An extra **code diagnostic on precisely the matched V2 point arrays**, with no new fit or role export, uses the previous/default cell diagonals; this isolates triangulation independently from across-u resampling:

| Real V2 condition | Rows | Triangles | Strict own crossing pairs |
|---|---:|---:|---:|
| Original unequal across-u + legacy diagonal | 694 | 11,808 | 87 |
| Equal across-u + legacy diagonal | 694 | 11,808 | 65 |
| Equal across-u + matched physical diagonal | 694 | 11,808 | 0 |

The latter two share **exact numeric P, mesh count, triangles, ring/rail indices and stations**, with only face index tessellation changed. Independently evaluated using the actual existing strict gate on stored Float32 geometry promoted to Float64. All four evaluated sets (including later V3 below) have 33/33 Euler2, no nonmanifold or wrong-directed edges, positive volume. No inference that different across-u rosters had identical sampled P. Not a synthetic primitive or new parameter optimization.

Later actual V3 includes separate source partition, smoothing/rest clearance, and adaptive row changes; it is not the controlled diagnostic. The role's actual V3 33-leaf/667-row/11,276-triangle mesh P/I/rail/volume, selection and required rows reproduce exactly with the optional mode. The frozen existing native candidate GLB `ca6abc5f...` raw native P/I and evaluated rest topology verified all 33, whole active 58,796 triangles/81 parts. Original role context-contact receipts still report 3,178 interlock crossing pairs at rest and Idle 1s; head/eye-mouth/other host zero in those recorded states. Those context counts were **not** independently recomputed by this utility replay. No whole-groom art, source likeness, contact-free or production claim.

Earlier actual Q3/e21 three observed-control B candidate meshes via **default** path, generated JSON and all six original full/adaptive native diagnostic GLBs remain byte-exact. Earlier source-shape/3D/contact/visual negative unchanged. Analytic unit diagnostic original36→58 standalone, and combined with separate actual Manju exact-apex correction 72/72; analytic tests are implementation correctness only.

## Sole-writer patch and replay

Use `matched-diagonals.patch` **after** the separately authorized exact Manju apex patch. `verification.json` contains three exact post-apex base and final SHA256 values, and current apply-check passed against actual staged post-apex preimages. The merged module differs from the actual-tested standalone optional module only by the three previously verified exact-apex-copy lines; regular finite actual Willow rings never take that branch. The combined 72-assertion software suite was executed. `matched-diagonals-standalone.patch` is provided solely to reconstruct the exact experimentally replayed old-preimage/standalone implementation; **do not apply both patches** to canonical. It leaves the pre-apex source unchanged elsewhere. The previously established apex and optional matched modes are separate, not a default change. This handoff has no source/control coordinates, private generated arrays, GLB, texture or assets; all original artifacts stay on the role's private workspace.

With the original exact module and patched standalone module next to their unchanged surface/brush/curve dependencies, the original private role files (hashes checked) and isolated output paths:

```sh
node check-willow-matched-replay.mjs "$ORIGINAL_MODULE" "$STANDALONE_MATCHED_MODULE" "$PRIVATE_ROLE_RUN" "$PRIVATE_EQUAL_U_DEFAULT_OUTPUT" replay.json
python check-willow-physical.py "$REPO" "$PRIVATE_ROLE_RUN" "$PRIVATE_EQUAL_U_DEFAULT_OUTPUT" replay.json physical.json
# Default native e21 replay from previous actual source observation controls
python tools/qa/check-paired-sheet-native.py "$REPO" "$E21_PRIVATE" "$FRESH_OUTPUT"
node tools/qa/check-paired-sheet.mjs
```

The exact original private role V2/V3 source, control and candidate digest roster in `willow-replay.json`; actual measured independent topology/native and original context receipt lineage in `willow-physical.json`; earlier six-native default parity `e21-exact-parity.json`. This is a useful source-backed engineering method and controlled real diagnostic, not a new Q/e, role or synthetic figure.
