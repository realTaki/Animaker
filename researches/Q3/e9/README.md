# Q3/e9 — Editable groom control and reuse

**Phase I: completed, negative at the frozen absolute preservation gate (51/59).** Eight sampled real source sections and a closed paired-rail cubic crescent provide substantially better geometric shape preservation than a flat single card on six original anime hair locks. The method remains inadequate to replace the original authored shape controls universally, and introduces three previously absent interclump contact categories in the Willow assembly. The sources are actual original role geometry (Willow G42 and Manju R85), not synthetic examples. Phase II cross-role donor fitting and rigged hair motion were **not executed**.

[One current executed notebook](experiment.ipynb) • [Frozen protocol](protocol.md) • [Actual comparison](run/actual-comparison.jpg) • [Full result](run/evaluation/result.json)

## Result

| Native fixture | B flat mean held IoU | C closed mean held IoU | C surface RMS/H | C triangles |
|---|---:|---:|---:|---:|
| Willow long S blade | .7633 | .7982 | .011110 | 1296 |
| Willow center curl | .7059 | .8975 | .005445 | 624 |
| Willow cowlick | .7430 | .9569 | .000957 | 552 |
| Manju crossing rear lock | .9223 | .9503 | .003292 | 888 |
| Manju central plication | .7361 | .9276 | .003500 | 888 |
| Manju crown stray | .6728 | .8926 | .000859 | 888 |

Willow role mean .7374→.8842 and Manju .7770→.9235, both below the frozen .95 whole-role threshold. C geometric surface RMS decreases against B on all six; absolute rest RMS for Willow long is .01111 > .01. C rest/edit closed self0 and no increased head strict pairs. The selected Willow contact count 28→82 (three new semantic contact categories, 54 additional pairs). The selected Manju context has 3477 native strict pairs at rest, C 3363; under prescribed edit 3497 native→3405 C; no new Manju semantic categories. These existing contacts are not hidden by a claim of shape quality.

Both compact candidates use the same eight source stations and are capped at native triangles, with different active scalar DOF (B54, C102). All tip-target and protected proximal edit errors are exactly zero because one known analytic support field is applied; this is a functionality/cost measurement, not a human-agent speed or art claim. One-thread warm deterministic build+edit timing is roughly .46–.52 ms for B, .91–1.43 ms for C. Actual exported GLTFLoader P/I/UV exactly matches all 36 nodes in the three ordinary GLBs. The actual source turntable context is not a calibrated truth; native mesh is the exact reuse target. Held evaluation uses eight fixed true projections independent of the eight sampled ring stations. The fitting code receives no other native ring coordinates or assembly geometry. User-originated inputs and the role-authoring source are referenced by exact hashes, not redistributed in this experiment folder.

Use a flat card for intentional single-sided/mostly fixed-view planar details when its off-axis silhouette is appropriate. Choose physically closed paired guide sections for visible volumetric tips and turntable hair; preserve authored shape where compact interpolation loses local S-flow, and retest actual closed assemblies after every representation conversion. Do not treat the current eight-station compression as a default or as evidence that the complete hairstyle has passed. Q3/e7 is existing real game-hair card representation; this phase tests *reuse and editable native locks*; Q3/e8 is the full sheet-vs-lock construction question from a drawing, with a distinct silhouette/contact and style judgment. At reporting time PR [#12](https://github.com/realTaki/animake/pull/12) head [4ef5f44](https://github.com/realTaki/animake/blob/4ef5f44d0c3a78be8b216f21065fdb18d6dc2ea9/researches/Q3/e8/README.md) reports 48 hand-traced locks, large existing crown crossings and missed held outline threshold (mixed); its weak builder-agent visual preference is not independent human validation. E9 phase I does not substitute for that study or re-evaluate it.

## Reproduction

The source assets remain in the existing role-study and versioned native export workflow. Use the original ordinary Willow G42 fixed-pigment GLB, original G42 authoring JSON, exact 00f8 current head GLB and head geometry JSON, and existing Willow silent source video. Use the actual Manju R85 native ordinary GLB and canonical authored guide/sweep source plus the known real source video. Exact SHA constraints are in [config](config.json). No other model downloads are required. Use a machine with Python NumPy/SciPy and Node 22/Three r179 in the existing repository dependency environment.

    python replay.py \
      --willow-hair /path/to/willow-segmented-G42-fixed-pigment.glb \
      --willow-guide /path/to/groom-G42-authoring.json \
      --willow-head /path/to/continuous-head-current-wip.glb \
      --willow-head-array /path/to/continuous-head-current-wip-mesh.json \
      --willow-video /path/to/willow-gemini-turntable-silent.mp4 \
      --manju-hair /path/to/semantic-rig.glb \
      --manju-guide /path/to/layered-hair-guides.json \
      --manju-sweep /path/to/swept-ribbon.mjs \
      --manju-video /path/to/gemini-full-body-with-hair.mp4 \
      --strict-gate /path/to/base/qa/strict_crossing_gate.py \
      --out /path/to/new-e9-replay

This replays input partition, observation-only fitting, candidate GLBs and ordinary loader verification, held numeric evaluation then native reference ordinary GLB, and compares scientific fields and ordinary binaries to the frozen result. The first metadata-only prepare assertion (165 region=hair nodes including 92 actual decorations) was fixed before fitter input or any candidate/held score; the intended 73 physical meshes and all locked selected IDs are unchanged. The initial and final preregistration manifests and exact correction/equivalence receipts are preserved. The report notebook can be opened without external data. Source primitive data is not duplicated here: source and candidate array hashes, ordinary GLB hashes, actual stock capture proof, result metrics and the authorized actual figure suffice for evaluation/replay when original role sources are present.

Authoring/analysis sources: [partition](prepare.py), [fit](fit.py), [GLB](export.py), [standard loader](validate.mjs), [held evaluator](evaluate.py), [replay](replay.py). [Actual stock viewer](viewer.ts) and the local capture and figure scripts provide the same ordinary camera comparison.

## Independent measurement audit

Independent read-only actual binary, raster and contact audit; no refit/rerender. 51/59 strict negative. All 36 actual GLB P/I/UV/N arrays and 288 held camera/arm/phase silhouettes exact; C 12/12 closed oriented; contact categories reproduced. Each B open card has one same-directed shared root-cap edge [0,1,2] vs [1,2,3]. Stored normals finite and independently derived; root shading orientation flawed. Double-sided geometric masks/distances unaffected; C orientation valid. No correction or new run. [Exact scope](independent-qa.json).

## Phase II — actual visual cue observability (negative)

A matched native display test uses the same six locks and full occluding context with smooth/flat/true visible triangle-wire renders. Willow flat rail recall 80.91% vs smooth 94.26%, width 40/44 vs 42/44, row support 33/80 vs 41/80; wire row 79/80 but rail precision 27.50%. Manju only 1/96 width pairs eligible and abstains. Known visible ROI and oracle-projected endpoints score cue observability, not automatic reconstruction. No new model or retune. [Phase II protocol/results](faceted-cues/README.md), [peer QA](faceted-cues/independent-qa.json), and [current executed experiment](experiment.ipynb). Original Phase I 51/59 remains unchanged; its original source handoff manifest and previous reader digest are preserved in Phase II archive lineage.
