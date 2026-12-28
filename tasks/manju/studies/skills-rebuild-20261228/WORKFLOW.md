# Manju — timed practice rebuild from the actual reference set

**Status: genuine full-role WIP; not an accepted character.** This is a rebuild task, not an additional Q/e or causal comparison. The experimental skill chain runs on the actual user-supplied Manju inputs; the historical production role / prior marker head enter only the visualization comparison, never the new geometry. Existing source-camera and manual landmark/ear annotations from Q2/e17 and Q2/e14 are reused and checked on the raw film. This is therefore **not** a blank-input or held-identity trial, nor a comparison of independent annotation time.

![Actual reference and final model](overview-user.jpg)

## 1. Inputs, toolchain, scope

Original designer/AI input files in `tasks/manju/inputs`:
- `design/generated-front-concept.png`: front anime sailor-uniform design.
- `turntables/gemini-bald-bust.mp4`: actual 240 frames, 720×1280 at 24 fps; selected bald turn 0–236, mirror/jump at 72–74.
- `turntables/gemini-full-body-with-hair.mp4`: actual full-body motion/turn, 240 frames, 720×1280 at 24 fps.
- `views/body/generated-four-view.png` and `views/head-with-hair/generated-eight-view.png`: visible design proportions and hair shapes. Generated side images are not calibrated truth.

`input-receipt.json` records exact file bytes and SHA-256. The project was read-only from initial main `a0aff4f53d1b05ee58c7e3fa4db0fa3222424fd5`; every relevant shared operator/annotation hash is in the receipt, verified unchanged at later canonical `55ad0ad5b5fa0ff3be9481ff2c699030cb6ec845`. PHX ARM64, 4 available cores, Python 3.14.4, NumPy 2.3.5, SciPy 1.17.0, OpenCV 4.11.0, Pillow 13.0.0, Node 22.22.1, existing Three.js dependency. Concurrent separate user-authorized role agents used PHX; no new paid/GPU/model runs. Fitting/QA BLAS/OMP limited to one thread. No timed annotation redo, no benchmark comparison against a human.

## 2. Actual workflow and decisions

| Time (UTC), Dec 28 | Observable milestone | Actual running-time receipt |
|---|---|---|
| 20:12:29 | Task started, canonical baseline read, skill guide/input review | inclusive start |
| 20:13:20–20:14:39 | `film_head.py check` on exact annotated source | 78.55 s, peak RSS recorded as 1,733,376 KiB |
| 20:14:03–20:15:43 | `film_head.py build`, fresh geometry, source texture, apertures | 99.91 s, including failed final Chrome presentation after export |
| 20:15:39 | First actual reconstructed GLB written, native readback PASS | first bare head file |
| 20:18:03–20:18:21 | `ears_from_pictures.py` on source frames 0/88 | 17.69 s; two alignment LOOK flags retained |
| 20:18–20:19:24 | Manual source-proportion body/hair and shared skeleton code; corrected sentinel interpolation bug before first accepted-for-evaluation bbox | actual first full GLB write 20:19:24 |
| 20:20:24–20:20:47 | First actual full/head/style/pose multi-view render | 22.49 s; first complete styled image 20:20:43 |
| 20:20:47–20:21:47 | First geometry/visual review and defect selection | bounded review interval, not stopwatch |
| 20:21:47–20:22:11 | First actual strict topology/contact QA | 24.27 s |
| 20:22–20:24:32 | Structured hair repair: shared crescent guard, narrower ordered monotonic scalp sections, clear scalp support, initial bib | tool guards + 21.71 s render / 26.59 s QA |
| 20:24–20:25:41 | Source-supported seat adjustment of real curls behind sleeves, independent pink underlocks, collar triangle-ray attachment | final GLB mtime 20:25:41; assembly script 0.728 s |
| 20:25:41–20:26:22 | Final actual render/neutral physical checks | render 28.72 s; QA 36.40 s (overlap) |
| 20:26:56–20:27:20 | Correct source mask generation, by the original head-film matte rule; no geometry edits | render 23.16 s; exact raw masks retained |
| 20:27:33–20:29:59 | Nine additional actual native pose category-contact evaluations | 146.31 s |
| 20:31:04–20:31:14 | Actual same-camera/crown-normalized prior-bust vs new panel | 9.80 s |

Phases overlap (check/build, render/QA), so wall times should not be summed. Reported durations measure observed subprocess wall time, not exclusive CPU seconds. Agent decisions/coding/inspection and PHX concurrency account for the remaining wall time. Queue delay was not separately instrumented. Inclusive time to last new actual evidence 18m45s (20:12:29→20:31:14 UTC); first valid full version 6m55s, final geometry 13m12s, actual final QA/diagnostics occupy the remaining time. Final documentation seal is separately timed in the run receipt.

**Head/neck.** Checked source-only annotation overlay, then used the shared film head workflow (tracked yaw, connected head/neck, actual eye and mouth cuts, source-derived color). Found trusted angles for 166/237 frames; 34 shape fitting frames. Readback 11,834T and 0 strict crossings, folds, zero-area, or wrong winding; 96 actual skin open edges (expected). Reported unused-frame score 0.27% H excludes ear rows and per-frame median horizontal slide. This is a registration-dependent shape residual, not an independent head reconstruction. Rear paint is approximate (no nearby trusted rear frame). Actual ear trace loops are not generated mesh data: reuse prior verified marks from source, with original 520×620 crops. Ear tool adds 2,344 triangles to carrier without new self/topology problems but warns of −4.4% cheek width and +3.6%-of-height forward painted-ear placement discrepancy; retained explicitly as provisional.

**Hair.** New role-authored 6 fringe sheets, 8 rear sheets, 5 inner dusty pink sheets, 2 long temple sheets, 6 curved/side sheets, and 1 ahoge. Root sectors use actual source-derived scalp geometry, monotonic depth sheets and real thin shells; independent guides, no cap. Reusable `taperedLockData` from the layered-lock skill validates six curls; the first wider curves rejected with real facet-fold failures; narrowed width profiles passed, the final shared-library curls retain checked guide arrays. Actual source shows swept short outer fringe, long pink inner side locks, dark back and lower pink tips, shoulder-level curled tips. Moved curls behind the sleeves and built independent underlocks rather than recoloring holes. Some visible roots still appear attached poorly, some crown seams and lower clumps remain too regular. No HJT source coordinates, triangles, or textures read.

**Body / clothes.** From visible front/four-view actual design, author head-height-normalized sections for A-pose shoulder, elbows, waist, 24 thick-hem skirt pleats, thighs/knees, socks, brown loafer soles/uppers, individual hands/digits, sailor collar pieces and double stripes, ribbon knot/tails. Actual body/arm triangles provide the front/back ray support for the repaired collar and stripes. The garment parts are independent procedural physical meshes, not watertight complete body skin. Native 18-joint skeleton uses normalized four-weight skinning; three genuine rotation clips (Look right, Gentle wave, Step in place; each return to rest). Head/optics source color and native UV texture preserved under scale. No facial morphs added: eye pieces are open shallow optical patches, mouth is an open recessed pocket; closed independent globe, teeth/tongue, correct blink and oral articulation still require anatomical work. The head skin neck and garment/skinside connection overlaps but is not a welded body seam. A duplicate display name of head mesh and head joint does not invalidate index-targeted animation, but should be disambiguated before production name-based editing.

## 3. Results, art, physical and motion

| Actual geometry result | First full pass | Structural sheet repair | Final seat/underlayer repair |
|---|---:|---:|---:|
| Triangles | 39,582 | 40,502 | 43,002 |
| Strict hair self-crossings (sum over individual parts) | 571 | 0 | 0 |
| Strict hair interpanel triangle pairs | 6,994 | 4,228 | 4,008 |
| Strict head × hair | 375 | 149 | 149 |
| Strict body × hair | 484 | 530 | 292 |
| Strict head × body | 299 | 299 | 299 |
| Sharp folds >170° (per part) | 120 | 95 | 100 |
| Degenerate / overshared edge / wrong winding | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The final GLB has 22,337 raw vertices, 43,002 triangles, 85 named primitives/parts (14,178 head+eyes+mouth, 18,588 hair in 28 separately editable leaves, 10,236 body/clothing across 53 parts), and is 2,202,444 bytes. SHA-256 `f0bdb9c45d722cc6333d8211ef24bb41a090a807d85f3791aae7cc9e5ddd77dc`. Previous production bust has 202,552T; different geometry extent and topology, displayed as preexisting **bust** not a matched full-body baseline. The older marker bare-head comparison is 10,224T with source fit, not the starting geometry.

- Final actual bare head comparison, painter+ears vs original marker carrier, seven historical source views / common head-height-normalized pixel canvas: mean contour error 1.714→1.543 px; mean silhouette IoU .97280→.97515. Source pose is approximate; back/side yaw support uncertain, diagnostic only; the new shape uses essentially the whole film and these are not blind held-out images. Crop is y20..305 on a 350×320 canvas. After seeing anomalously low silhouette scores from the dark-body threshold on pale profiles, recomputed all bare masks once using the original shared film crop/matte, true masks retained (`registered-mask-evidence/`). No camera or geometry retune in this correction.
- Final full character, six actual source film frames, source-only overall height registration and approximate 0/±45/±90/180 nominal angles: mean contour 6.989 px, IoU .73743. The source differs in pose and image generation, no true cameras or full prior character available. Do not treat as geometric accuracy guarantee.
- Three actual native clips ×5 sampled states: all finite, same indices, no near-zero triangle double area in sampled states and exact return to zero displacement. Max peak movement 68.14 mm head turn, 297.85 mm wave, 81.20 mm step on final full model (see actual final receipt); actual reported native trajectory and contact are not swept collision certification.
- Actual nine additional posed samples: head×hair 149 throughout, body×hair 229–406, head×body 299–301; the head turn can increase hair-body intersections above neutral 292. A category-crossing pair is a strict noncoplanar triangle intersection, not a body-penetration volume. Intended overlaps (layer seats, hidden seams) are included; visible artifacts and substantial remaining pair counts block release. The thinner hair repair's much lower crossings and better curl/underlayer silhouette are **real engineering progress**, but the full character still visibly fails the target: front bangs broad round vs pointed, hard orbital/cheek/chin surfaces, short apparent neck, shoulder sleeves blocky and less draped, long rear clumps too parallel with interrupted roots, pink tips too regular, hands/shoes simplistically articulated, sailor collar/bib still less natural than source. No AAA, no art acceptance.

**Figures:** [full reference/color/clay/contour](full-body-source-actual.jpg), [actual bare source/prior/clay/wire](bare-head-source-actual.jpg), [styled source/prior bust/current/clay](styled-head-source-actual.jpg), [matched old/new bust, one crown/H normalization and common actual camera](matched-bust-source-old-new.jpg), [native motion](actual-poses.jpg). Original first pass and structural style boards retained as evidence, not extra public checkpoints.

## 4. Reproduction

From the same private repo, with actual current source; the model files and real diagnostics are local outputs, role production untouched. See source/receipt manifest. `notes.json` contains existing raw source annotation; regenerate its `film` value from the current repo location. Local baseline inputs for comparisons are existing authorized prior artifacts, exact SHA-256 in the run receipt. No game-mesh input.

```bash
R=/path/to/animake
D=/path/to/private/manju-rebuild62
P="$R/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" "$D/preflight.py" "$R" "$D"
# Rewrite notes.film to R/tasks/manju/inputs/turntables/gemini-bald-bust.mp4.
cd "$R"
"$P" base/fit/film_head.py check "$D/notes.json" "$D/head-check"
"$P" base/fit/film_head.py build "$D/notes.json" "$D/head-build"
# Here the valid exported report.json showed PASS before a separate snap Chromium presentation failure.
# Continue only with fresh matching head GLB + PASS report, not any stale head file.
"$P" "$D/ear-inputs.py" "$R" "$D"
"$P" base/fit/ears_from_pictures.py "$D/ear-marks.json" "$D/head-build/head.glb" \
    --check "$D/ear-check.png" --output "$D/head-with-ears.glb"
# Nonzero LOOK qualification (source mismatch) is not a passed result; this WIP keeps it only
# after inspecting real no-new-physical-error report and actual source overlay.
node "$D/sheet-curls.mjs" "$R" "$D"
"$P" "$D/assemble.py" "$D" "$D/head-with-ears.glb"
MANJU_MARKER_BASELINE=/actual/private/marker-head-joined.glb "$P" "$D/render-board.py" "$R" "$D"
"$P" "$D/qa.py" "$D" "$R" "$D/manju-rebuild.glb" "$D/qa-final.json"
"$P" "$D/pose-contact.py" "$D" "$R"
"$P" "$D/overview.py" "$D"
"$P" "$D/matched-bust-board.py" "$R" "$D"
```

Browser limitation: native snap Chromium reported unavailable application-process tracking on PHX after the verified head export. Shared `base/qa/posed_glb.py` standard indexed/skinned GLB parse and `base/qa/render_views.py` nearest-triangle raster were used instead. The local adapter decodes actual GLB JPEGs and UV/barycentric vertex colors, provides mild deterministic diffuse and true geometric clay/visible wire. It is not a browser screenshot or PBR color management; physical geometry and original encoded material inputs are real. Standard host WebGL display still requires acceptance elsewhere. The current reader adapter gained an optional MANJU_MARKER_BASELINE path override after the diagnostic run (default and numerical operations unchanged). Source crops in the reader figures are actual authorized user inputs, not fabricated ideal shapes.


## Canonical WIP archive

Canonical study includes exactly one final `manju-rebuild.glb`, exact source and measurements plus small registered binary analysis masks and final visual boards. The previous bust is external only (not a full-body baseline). Original machine path fields were adapted to explicit replay roots: `notes.film` must resolve to the actual repo input; `MANJU_MARKER_BASELINE` is now required. Earlier model outputs and early review previews remain external with original digests in the lineage rather than duplicate GLBs/images. [Independent actual peer review](independent-qa.json), [original handoff and archive lineage](archive-lineage.json), [single current workflow reader](experiment.ipynb). The real candidate remains a research/practice WIP and does not replace any production role.


## One budget-reduction follow-up (rejected)

Hair 18,588→6,596T; broad head/cloth reduced while 8,353 protected ordered head triangles and selected native attributes exact. Actual 19-view IoU mean .99660/min .99227 and 15 held pose masks pass; new rear.03 × inner-pink.01 identity 0→16 strict witnesses at all 15 native states fails physical nonregression. Optimize/export 4.04 s, inclusive 10m22s including failed GLB bookkeeping recovery and contact audits. Independent exact selected motion, two actual raster masks, and alternate strict predicates; not exhaustive independent negative-pair replay.

See the appended [single current practice reader](experiment.ipynb), [independent peer receipt](budget-reduction/independent-qa.json) and [actual same-camera comparison](budget-reduction/comparison-compact.jpg). Prior source and original WIP GLB unchanged. The rejected candidate and full raw captures remain external by exact hashes in [archive lineage](budget-reduction/archive-lineage.json).
