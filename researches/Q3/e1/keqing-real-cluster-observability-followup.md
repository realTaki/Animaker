# Q3/e1 — actual hair-cluster reconstruction follow-up: correspondence, visible IDs and surface landmarks

## Decision

**Do not promote a reconstructed cluster yet.** A richer smooth editable ribbon family is promising on separately observed actual strands, but assembly is limited by observability and identity correspondence, not just surface sampling. Four sequential controlled real-source tests below diagnose that distinction. All preserve preregistered failures. They use the same selected actual lower hair cluster of a third-party anime model (four connected actual cut components, 135 vertices / 219 triangles), with fresh camera sets per test, not four independent source characters. Actual private source mesh, labels, images, manually marked pixel coordinates, point sets, controls and comparison boards are not redistributed. Camera rigs are known in these controlled source renders; this does not establish that AI-generated views have calibrated cameras, coherent identities, or useful visible marks. No production model or shared role modifications.

## 1. Full chosen lower cluster: actual joint fit failed

A prior image-mask source-based tracking experiment inferred five tracks, whereas the hidden actual plane cut had four connected components. Actual candidate before and after joint constraints used the same 597 vertices / 1,144 triangles. On six fresh held actual views:

- Mean IoU before/after .865435 → .845329; actual source gap false fill 911 → 920 of 4,536 pixels.
- Common visible depth MAE 6.64966 → 7.16091 mm, true symmetric sampled surface RMS 5.88179 → 5.78588 mm.
- Final exact strict triangle crossings 63: 30 within individual pieces, 18 in the declared narrow child-parent anchor band, 15 disallowed free contacts (three actual distinct first-four root inter-piece contacts and 12 child-parent outside the anchor band). Zero sampled SAT section penalty did **not** imply zero intersection.
- Only three of eight preregistered gates passed (held IoU, aggregate gap, child center attachment). Five failed including absolute 3D, non-regression, individual shape, root conjunction, free contact. Actual visual held source has separate rolled ridged overlap; candidates merge a broad sail and have ragged folds. The lower S curl is recognizable, not an artistic or physical assembly pass. Source itself is an explicit plane cut: separated actual cut roots are not invented floating geometry.

Frozen joint receipt 2cc7931191a29b61d91c4b7d56929bf400bc2a502ddfd6d0276b7d3e9a54b31b; actual held result fa49c033f2412cb049c51c0fe7fc714d84052412697352558ff0db4c35f5255c. Independent QA clipped the actual source anew, reproduced all six source/twelve candidate render metrics and sampled RMS, and confirmed visual failure. No retune.

## 2. Manual image-visible branch correspondence, before any mesh fit

Eight fresh calibrated actual neutral views (six horizontal, two pitched), four novel held cameras. Four-root count given to both arms from the prior experiment, not discovered. A uses anonymous silhouette backprojection and unique component tracking, abstaining at merge/split/loss. B uses the same images and manually marked visible branch centerline pixels by the agent, no source XYZ or actual component IDs. 172 raw marks, upper-bound 225.306 s wall (includes capture/tools/code delays; not precise hands-on time). B triangulates per-row x/z by rank-tested ordinary least squares with a bounded one-outlier exclusion; all raw marks still scored. Actual label permutation fixed on first two near-root rows only, evaluation after frozen predictions.

| Post-anchor metric | A anonymous masks | B manual RGB |
|---|---:|---:|
| Eligible visible component-view-row observations | 130 | 130 |
| Correct / claimed | 37 / 42 | 115 / 130 |
| Precision | 88.095% | 88.462% |
| Eligible coverage | 28.462% | 88.462% |
| Accepted query groups | 7 / 36 | 14 / 36 |
| Held correct / wrong / truly occluded | 23 / 3 / 2 | 49 / 0 / 7 |
| Held nonoccluded precision | 88.462% | 100% |
| Held correct / all potential | 23 / 144 | 49 / 144 |

Strict FAIL: B misses 90% primary precision; other five preregistered gates pass. The 100% held value is the selected visible accepted subset, not full trajectory/shape. Actual visual board shows B recovers the long lower S/tips while A loses all confident identity by row130. Main broad upper S visible-centerline residuals 8.1–19.0px show that apparent visible points are not necessarily one invariant material point. B 17/44 total groups accepted, 14 inconsistent, 13 insufficient (five single-outlier exclusions); post-anchor 14/36 accepted. Root labels remained known prior, no automatic semantic extraction.

Freeze 119ef8d4ed58339356033f9b7f89a51cc9ee016a5af9a8b14ecbf7beda6d31a3; result 3da8c268d1781eed4e419e0b0a8b2350dba11ab5470203ae6e9234a545df85e9. Independent QA regenerated eight actual train images/masks, exact candidate receipts, independently rendered source component IDs for all 12 actual cameras, brute-forced label assignment, and matched every primary/held point disposition. No mesh fit.

## 3. Ideal visible persistent component IDs: center-point observability

**Source-assisted oracle**, not deployable generated annotation: eight new actual horizontal camera views spanning a full turn. Source true frontmost component IDs rendered as four persistent flat colors; hidden fragments remain hidden. Fit has only visible color images, global masks, camera matrices and known four-root prior: no source XYZ or depth/amodal ID, no held views. A anonymous tracking same prior; B visible median pixel per component/row plus rank-tested multi-view LS; C same oracle input with visible-run strip consensus on 0.9mm xz grid, common global mask, unique compact region and agreeing directions; ambiguity abstains. Four fresh held cameras. Evaluate actual section support only after freeze by intersecting real source triangles at query height; closed segment loop parity and nearest boundary distance. Interior or within 1mm successful support, not an identified centerline/ridge.

| Post-anchor metric | A anonymous | B ID median | C ID strip consensus |
|---|---:|---:|---:|
| Accepted / 23 eligible groups | 0 / 23 | 16 / 23 | 15 / 23 |
| Eligible coverage | 0% | 69.565% | 65.217% |
| Accepted / all36 groups | 0 / 36 | 16 / 36 | 15 / 36 |
| Actual section interior / near <=1mm / outside | none | 16 / 0 / 0 | 14 / 1 / 0 |
| Actual evaluable support | n/a | 100% | 100% |
| Held correct / wrong / occluded | none | 59 / 0 / 5 | 54 / 0 / 6 |
| Held nonoccluded precision | n/a | 100% | 100% |
| Held correct / all144 potential | 0 / 144 | 59 / 144 | 54 / 144 |

C passes all six absolute gates but fails prescribed relative +15pp coverage (actual -4.348pp). Overall strict FAIL; no benefit from more complex strip consensus over simple median in this case. A has no post-anchor observations, not zero geometric accuracy. The broad main S label shows 4.6–12.41px median residual on eight upper levels; strip consensus finds several competing regions and broad 13–18.64mm-radius supports, only tip confident. Both oracle methods recover all four labels at some query points; seven/eight eligible groups still missing, and 13/36 groups not sufficiently observable. Actual held projection precision is only on accepted subset. Perfect visible component ID is useful but does not define persistent material path.

Protocol 423bac80ca91d780d54ba6454536170a26879a4c56c8c6a01d103cb5cbb72a26; prereg 9e0dca68add7e6f9b342e149cb6612368a4e19ac203e13604e21f80ab32f71ca; candidate freeze 09a551ae523658aa9e1e92d6b2e908327dc518dcfc942475e766a9139b073fcf; held result 33ae4f4d6c5e7d65a92bd97c199555cc924d2e69c0e32cec48993e971686cf06. Independent QA verified all preregistered and train/candidate file hashes. Separate matrix-solve pixel-center rendering reproduced all eight actual training masks and visible-ID arrays exactly; four held actual labels and every projected point disposition matched. Independent section parity/distance reproduced B16/16 actual interior and C14/15 interior plus one near; strict relative coverage failure retained.

## 4. Persistent true visible surface-edge marks and elevation

**Another explicit source-assisted oracle**, not source-independent point detection or authored semantic ridge recovery. Select actual physical two-face edge midpoints with unsigned geometric face-normal angle >=20 degrees; no open cut rim. Maximum angle/length/stable edge order in each of four equal-height bins per real component, all16 selected. Mark a point only when actual continuous double-sided source ray confirms foremost visibility and integer image pixel belongs to same visible component. No hidden point, y prior, XYZ, normals, angle or source geometry supplied to solve. These are genuine persistent high-dihedral surface-edge landmarks, not necessarily a continuous authored ridge. Both arms eight fresh identical yaw views, H horizontal versus E alternating +27/-27 degree elevation; ordinary LS 3D triangulation needs >=3 marked views, rank3 condition <=5, RMS coordinate <=1px / max<=1.5px. Four separate held views; actual source point error and held true visible marker reprojection evaluated after freeze.

| Metric | H horizontal | E alternating elevation |
|---|---:|---:|
| Actual observed marker pixels | 52 | 54 |
| Accepted / all16 selected | 8 / 16 | 10 / 16 |
| Coverage | 50% | 62.5% |
| Actual 3D RMS mm | .179337 | .168486 |
| Actual 3D p95 mm | .276152 | .240637 |
| Held visible predicted / true observable | 17 / 32 | 20 / 32 |
| Mean held reprojection px | .345499 | .346809 |
| Max held reprojection px | .771450 | .710783 |

Four accuracy gates pass, but coverage >=75% and +15pp gain both fail (+12.5pp actual). Overall strict FAIL, despite genuine very accurate recovered visible fixed points. Elevation changes which markers are observable: per-component H/E accepted count 1/3, 3/2, 1/4, 3/1. This is not a universal benefit or a recommendation to replace all horizontal views. Accurate sparse triangulation does not establish continuous shape, hidden topology or hair aesthetics. Actual held private comparison confirms observed true point positions, not a mesh.

Protocol 314b9133f8064d77c1174385054b623c16dea73eb3051c46e3205b7d1983fedc; prereg f24d0417553255dee231ccd2d689fc809477299ef0eadeaa17b006de6dff65b1; candidate freeze 13ee4769fe34f17182a63753ebea227d42e3695f809801ebe4578629a2656058; held result 122470958225ac052d93db559fa8216eda532b503a73fe8da9b5ad111f87a048. Independent QA reproduced all manifest hashes, actual 16 surface-edge selections/dihedral ranking, exact continuous-ray visibility plus pixel-center marks in all 20 actual views (16 train, four held), and accepted matrix/residual certificates. Actual 3D error and held true projection metrics reproduced; both coverage gates fail. Both final boards independently viewed: stable recovered points remain sparse, no continuous source likeness claim.

## Next decision: view acquisition and actual persistent cues

- Ask for a consistent flat-ID major hair-lock pass in addition to neutral RGB, same branch colors across views, plus a few stable marked visible physical locations on crest/bend/root/tip where they can be identified. Never relabel a different strand by yaw, reveal hidden fragments, or mark an apparent moving center as a fixed point. Surface markers are preferable for actual triangulation; a centerline is not directly observed from arbitrary different faces of a wide ribbon.
- Use a mixed camera plan rather than replacing horizontal turns: start with four well-spaced level yaw views, then reserve four complementary elevated and depressed views at yaw directions that address under-observed landmarks. Count acquisition budget, marker visibility and actual noncollinear rank/condition; avoid pretending to know visibility before a camera is observed. An empirically testable next protocol compares same eight-camera budget H versus predefined mixed H/E on a fresh real-source camera split (or a new source), with fixed marker identity selection and independent held points. A mixed plan is a proposal, not a demonstrated optimum. Exploratory training-only planning on the already acquired 16 actual camera lists: enumerate all 256 ways of choosing one horizontal/elevated camera per yaw, count only >=3 visible views and rank3/condition<=5 (no triangulation or source truth/held input). Maximum is 14/16 landmarks (3/256 choices); among 36 balanced four horizontal/four elevated plans (two positive/two negative elevations), maximum also 14/16 (1/36 choices). H and E alone give 8 and 10. This apparent upper bound selects after observing all 16 cameras, so cannot be reported as an eight-view acquisition result or confidence that a prospective mix will achieve 14. Most balanced plans reach 7–12; selection itself is the problem.
- For AI-generated source references, camera calibration, coherent identity, actual marker observability, and consistency must be checked separately. Oracle labels in this experiment are best-case known-source visible cues, not claims that image generation produces those labels reliably.
- Continue to geometry only when relevant branch identities and coverage, point/cross-section rank and independent actual holdout support pass, then test editable smooth primitive shapes and strict assembly contacts. Do not add vertices or reinterpret insufficient views as precise 3D constraints.
