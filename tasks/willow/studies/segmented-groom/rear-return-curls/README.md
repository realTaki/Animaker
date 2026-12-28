# Willow: paired source boundaries and two independent rear return curls

**Scope:** actual Willow G30 to G42 (original source-authored role-specific hair, no external mesh or topology imported). This is a retained local rear-groom refinement, not whole-character art acceptance or a separate research question. Close black-and-white hair and opaque head exposure remain unchanged in important areas; the user-facing site should continue to distinguish the complete older role from this study.

The actual reference is the existing Willow Gemini silent turntable, SHA256 `e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b`. The rear observation is native frame f599, with side observations f559/f659 and source front/oblique f479/f539/f679. Generated source angles are nominal and the source changes shape in other views. Actual rendered geometry is always world +Y up, +Z front, the same orthographic camera and exact current head `00f8b9b026306a58c9213d785501ead85c908a7e5132d33970f71772aac71ed1`.

## Mechanism

1. Inspect the actual enlarged rear f599. The large G30 outer blade R5 has a single broad lower taper even though two independently curling source boundaries and negative space are visible. Directly trace paired continuous left/right source rails to actual pointed tips; interpret 3D depth using the prior independently authored side support (no true calibrated depth).
2. Reallocate R5's 54 existing rings into 46+8, preserving 30 original shared crown rings. The new slender outer return is separately closed and attached at one exact original parent point.
3. Reconstruct the central R6 lower taper using the same 26 rings. Smooth the turning section depth span and progressively project the terminal chord to its local tangent plane, bounded by bend radius. G38 initially added self contacts, G39 resolved most through continuous section frames, and G40 resolved the two remaining observed exact self-pair sites by one quad diagonal flip each without changing vertices.
4. G40 reduces false excess silhouette near the two narrow tips but misses too much real source support. In the same f599 source, the lower adjacent inner curl between R4/R5 is visible. Retain the outer return and restore source-supported inner rail only; reallocate ten of R4's lower ring rows into a separate original inner curl while preserving 30 exact shared upper rows. Source fit at the central R6 near gap guides only the inward/outer relevant rail; the original pointed tip stays fixed. Two new exact self-contact sites in G41 are resolved by local diagonal choice in G42 without new geometry changes.
5. Every edited clump remains independently editable, actual source-root topology remains closed, and no globally visible cap or extra triangle budget is introduced.

## Actual results

| Metric | G30 | G40 | G42 |
|---|---:|---:|---:|
| Independently closed clumps | 27 | 28 | 29 |
| Actual ordinary GLB triangles | 18,216 | 18,216 | 18,216 |
| Strict self pairs | 18 | 18 | 18 |
| Strict interclump pairs | 88 | 88 | 88 |
| Strict hair/current head pairs | 0 | 0 | 0 |
| Potentially near-visible old interclump witnesses (8 views) | 88 | 88 | 88 |
| Rear overall silhouette IoU | .8338 | .8272 | .8513 |
| Rear lower silhouette IoU | .8336 | .8228 | .8621 |
| Local outer return IoU | .6410 | .5340 | .7927 |
| Local center terminal IoU | .9004 | .8842 | .9471 |
| Local outer excess pixels | 310 | 42 | 85 |
| Local outer missing pixels | 730 | 1,183 | 469 |
| +90 side source corridor recall | .9071 | .8835 | .8837 |
| -90 side source corridor recall | .9670 | .9459 | .9463 |

Both independent actual stock six-view captures used a fresh local browser, exact same head and source geometry/material convention, and verified loaded binary hashes. Actual P/I decoded independently from the ordinary GLB confirm the all-arm topology and physical counts at stored Float32 precision. All 29 final clumps have zero boundary/nonmanifold/degenerate triangles. Opaque head exposure observed in the six close views is unchanged (pixel counts identical). Eight actual geometry depth buffers identify **all** of the pre-existing 88 strict interclump witnesses as potentially visible under the 2.5 mm rule; they are not called safely hidden.

Rear source-local area improvement is substantial, especially the two independently visible returning silhouettes, and the source comparison shows less blunt slab tip geometry. The side-view support regresses by roughly 2.3pp and 2.1pp, and the broader upper/crown/temple hair still differs from the design. The final role should remain a *scoped rear research candidate*, not whole art accepted. These source masks are evaluated at the same nominal registration used to author portions of the candidate; the rear improvements are same-source fit, not novel-view ground truth. Source f559 and f659 differ in their styled wave/curl arrangement.

## Reproduce

Use existing G30 authoring and geometry JSON from the retained previous study and ordinary identical head GLB. Use the unchanged original source-crop preparation and environment. The exact four geometry/diagonal stages, export and pigment augmentation are:

```sh
python src/refit_observed_rear_curl_pairs_G39.py
python src/resolve_rear_curl_diagonals_G40.py
node src/export.mjs G40
python src/portable_hair_pigment.py G40
python src/restore_observed_inner_curl_G41.py
python src/resolve_final_curl_diagonals_G42.py
node src/export.mjs G42
python src/portable_hair_pigment.py G42
python src/audit_groom.py G42
python src/audit_actual_current_curl_pair.py
python src/visible_crossing_audit_current_head.py G42
# Re-render all arms at fixed camera (author local optional capture wrapper)
# or use the existing observed capture files with verified SHA.
python src/evaluate_rear_curl_pair.py
python src/evaluate_final_rear_curl_pair.py
```

The strict-crossing helper and actual head reader use the existing role worktree layout on the author's machine; adapt only dependency path wiring when integrating the source into the canonical research/role folder. Keep the source lock and original output hashes distinct from any portable path-only adaptation. For a stock ordinary screenshot, use the same viewer-crossings and viewer-bust45 source with exact head and candidate. Use the existing isolated CDP capture to verify hashes, or any equivalent ordinary GLTFLoader and same camera/light settings. The actual evidence receipts below record the selected renders; the source-region metrics use the corresponding actual images and original crops.

The final exact groom authoring geometry source SHA is `435bfd02ec74e342db8d3ebb242e61aed1f3566cdc074ee3ec5162e8bd7271d7`. The ordinary GLB SHA is `5de3cca9467de26c35c1292fc0091c9bbb1bb91b3ac81278c5b84039b9c608e0`; fixed pigment `fd2dfacac69e3cb29b8532e091996c7400c115a7d0a42eeb9a94af9a9c1eb646`. Final actual comparison board `8f42ebd955ecb508ece606c2345bc2ac4df9d0c7acedf3dfe8a832064a24f536`. The source package contains original editable role code/receipts and actual comparison only, not downloaded third-party assets.

## Canonical replay entry

Use [replay.py](replay.py) with the already-built [G30](../README.md) run, both exact current-head files and the earlier physical head mesh (for the historical geometry gate). First run with `--check-only`; remove that flag and add a new external `--out` for the four original source stages, export/pigment checks and contact audits. Geometry source files are exact except for explicit environment path wiring. The [relocation receipt](source-relocation-receipt.json) records original and portable hashes and the excluded derived arrays; [original source manifest](original-handoff.sha256) preserves the full historical handoff identity. The [selected real comparison](evidence/G30-G42-source-curl-comparison.jpg) and [compact visibility receipt](evidence/visible-crossing-G42-aggregate.json) preserve the scoped evidence without publishing raw witness coordinates or extra model copies.

## G43 — one local root-seating test (rejected)

The [actual G43 follow-up](root-seating/README.md) seats the U3 underlayer root at the nearest oriented parent surface, retaining other positions and the head. Target contacts 32→0 and total interclump pairs 88→56, with no new contacts or meaningful silhouette change; one incident physical edge increases 11.64°→98.59°, failing the locked fan-quality gate (7/8). The [actual ordinary comparison](root-seating/evidence/root-seat-actual-board.jpg) shows the removed spur, but G42 and the production role remain unchanged. The [archive and exact input-lock notes](root-seating/ARCHIVE.md) preserve source history and reused helper identities.
