# Steps a tool measures

Run these instead of judging the picture. Each gives the same number every time, so two rounds can be compared, and each says what it cannot see. Commands run from the repository root and need Python with [`base/qa/requirements.txt`](../../../../base/qa/requirements.txt); none needs a browser, graphics card or Blender. The last table lists what still needs a person's or a model's eye.

## Before modeling

| Step in the guides | Run | Read |
|---|---|---|
| Opposite panels, flips, repeated sides ([input guide](../inputs-camera/guide.md#1-turn-the-design-into-usable-references)) | `python base/qa/opposite_views.py SHEET.png --a x0,y0,x1,y1 --b x0,y0,x1,y1` | Mirror fit against direct fit of two panels 180° apart |
| Which way a side panel looks | `panel_check.py` below, with any rough model that has a nose | It names a panel that fits the other side better |
| Can this normal or depth map be used ([map contract](../../../../tasks/README.md#registered-guidance-maps)) | `python base/fit/guidance_maps.py normal MAP.png --panels 3 --whole --check` (or `depth`) | Share of real directions, swapped or flipped channels, clipped or empty range. `--whole` only for a whole head or figure: on a crop, an ear or an eye correct normals can run "the wrong way". A pass means well formed, not true |
| Staged versus one-shot visible feature references | [Q5/e5 reader](../../../../researches/Q5/e5/experiment.ipynb), [fixed nominal masks](../../../../researches/Q5/e5/masks.py) | Actual equal-anchor generated sheets, observed side/part consistency, shared registration, extraction contamination and separate unknown occlusion. Role-specific fixed panel schema and masks; check title/background isolation before interpreting the payload. |
| Depth from trusted normals, inside smooth regions | [`base/fit/normal_integration.py`](../../../../base/fit/normal_integration.py), the winner of [Q2/e9](../../../../researches/Q2/e9/experiment.ipynb) | Needs known cameras, masks and part labels. Give the jaw and the neck behind it different labels, then check with `outline_support` |

## Every round of shaping

| Step in the guides | Run | Read |
|---|---|---|
| "Render at the panel's angle", silhouettes, clay, visible-edge wire ([stage snapshots](checkpoints.md#2-stage-snapshots-recommended-milestones)) | `python base/qa/render_views.py MODEL.glb OUT --yaw 0,45,90,180 --passes mask,clay,wire` | Exact cameras in `views.json`. Repeat a round with `--like OLD/views.json`. Form only: no textures or shaders, and an authored quad shows its diagonal |
| Width error and centre shift per height ([visible differences](checkpoints.md#5-measuring-visible-differences)), proportions against the sheet, cage lines on the drawing | `python base/qa/panel_check.py SHEET.png --glb MODEL.glb --out OUT --panel 0:x0,y0,x1,y1 --panel=-90:x0,y0,x1,y1 --wire '*cage*'` | Percent of the height, with sign, per tenth of the height, and a board. A bust needs `--sheet-lines` and `--model-lines`. Settle camera angle and pose first: both read as shape error. `panels.json` names what laying the figures together removed |
| Inside lines: eyes, mouth, inner hair lines | `python base/qa/sheet_overlay.py SHEET.png RENDER.png OUT.png --box x0,y0,x1,y1` | You still judge the picture, but scale and foot line are fixed |
| Signed error at chosen points over many registered views | `python base/qa/multiview_diagnostics.py manifest.json OUT` | Needs your masks and landmarks; use it when the panels are really registered |
| Holes, wrongly turned or zero-area faces, folds, self crossings | `python base/qa/mesh_report.py MODEL.glb --check` | Every mesh of the exported file |
| Joining a fitted patch to its neighbour | [`patch_seam_audit.py`](../../../../base/qa/patch-seam-audit.md) | Border positions, first-row turn and normals |

## Fitting and moving

| Step in the guides | Run or import | Read |
|---|---|---|
| Head and body rows from two views | [`section_rows.py`](../../../../base/fit/section_rows.py) | [Beginner methods](../research/beginner-modeling-methods.md) |
| Eye layers from two or more views | [`orthographic_patch.py`](../../../../base/fit/orthographic-patch.md), kept by [Q2/e2](../../../../researches/Q2/e2/experiment.ipynb) for thin optical layers | Orthographic views of one patch |
| Named controls against visible outlines | [`visible_handles.py`](../../../../base/fit/visible-handles.md) | Hidden points are left out for you |
| Blink, mouth, brow: new crossings at every weight ([blink QA](../head-face/eyes-and-expression.md#ocular-depth-and-blink-qa)) | `python base/qa/morph_sweep.py MODEL.glb --morph Blink --moving '*Lash*' --check` | New and gone pairs against rest at 19 weights, by part. `--with Joy=1` for coupled expressions. Name in-between targets in order (`--morph Blink_1_3,Blink_2_3,Blink`) or use `--clip`: one target alone is not the real path |
| Contacts in a clip ([deformation](../rig-expression-retopo/deformation.md#contact-and-rig-diagnostics)) | `python base/qa/morph_sweep.py MODEL.glb --clip Walk --steps 25 --moving 'Coat*'` | Name the moving parts, or every moving triangle is tested. `--keys` also stops at every key of the clip |
| Fringe edge and physical brow visibility at held angles | Specific-role experiment [Q3/e6](../../../../researches/Q3/e6/experiment.ipynb), source [runner](../../../../researches/Q3/e6/run.py) | Trace source line and depth occlusion on actual fixed geometry. Compare edge and visible share; brow-over-hair material remains a separate hypothesis. Requires the frozen role inputs and historical base, not a general shared command. |
| Whole groom outline, tips, layer and head contacts | Specific-role experiment [Q3/e8](../../../../researches/Q3/e8/experiment.ipynb), source [runner](../../../../researches/Q3/e8/run.py) | Compare fitted, check and untouched source views, then actual interpiece and head pair counts at rest and motion samples. Movement timing excludes collisions; use a native mesh gate for production. Preserve the original role source and selected locks. |
| Fixed optics, projected paint or optional yaw-driven morph | [Q2/e7 reader](../../../../researches/Q2/e7/experiment.ipynb), [actual evaluator](../../../../researches/Q2/e7/code/evaluate.py) | Role-specific registered visible proxy contours and actual open/closed native blink; compare an ordinary default GLB reload and a separately driven view. A low image error can coexist with ghosting or physical folds. |
| Authored semantic head apertures, actual posed boundaries and oral winding | [Q2/e13 reader](../../../../researches/Q2/e13/experiment.ipynb), [actual binary audit](../../../../researches/Q2/e13/actual-audit.py), [cap readback](../../../../researches/Q2/e13/oral-winding-followup/winding-readback.py) | Role-specific 18-state physical and directed-edge evidence; carrier, globe and cavity geometry distinct from source art. The corrected oral positions/morphs stay exact. |
| Native editable hair representation and local tip edit | [Q3/e9 reader](../../../../researches/Q3/e9/experiment.ipynb), [actual evaluator](../../../../researches/Q3/e9/evaluate.py) | Six real locks, held contour and surface shape, edit response and context contacts. Use a matched source and exact attachment; the flat comparator root-edge caveat is recorded. |
| Connected palm/finger cage and joint ring motion | [Q9/e9 reader](../../../../researches/Q9/e9/experiment.ipynb), [native geometry evaluator](../../../../researches/Q9/e9/code/evaluate_physical_fixed.py) | Role-specific equal budget, true cuff and mesh motion/native attributes, feature widths, joint turns and strict palm/thumb pairs. |
| Actual material foot plants and cyclic reach/velocity | [Q4/e7 reader](../../../../researches/Q4/e7/experiment.ipynb), [actual evaluator](../../../../researches/Q4/e7/code/evaluate.py) | Native retarget source, held sole material points and true lower-limb surfaces; contact gain does not establish dynamic acceptance. |
| Native secondary layer motion and rest-relative contact IDs | [Q9/e10 reader](../../../../researches/Q9/e10/experiment.ipynb), [actual evaluator](../../../../researches/Q9/e10/evaluate.py) | Role-specific native springs, multiple real motion conditions and frame states, actual tip travel and per-part pair identities. Check the soft root transitions. |
| Same-geometry semantic shading under moving light and rigid pose | [Q10/e5 reader](../../../../researches/Q10/e5/experiment.ipynb), [actual evaluator](../../../../researches/Q10/e5/code/evaluate.py) | Role-specific matched original skin P/N/I, held feature-edge contacts, shade components/contrast, moving-light sweep and head-vs-world light response; verify ordinary default restoration separately. |
| Source observation qualification and native expression controls | [Q4/e8 reader](../../../../researches/Q4/e8/experiment.ipynb), [actual evaluator](../../../../researches/Q4/e8/evaluate.py) | Known-camera role-specific CPU images, observable coverage/conditional MAE, held true peak timing and independent native clip/readback/strict contact gates. RGB evidence and native geometry qualify separately; unknown responses stay unknown. |
| Fixed target UV packing, mip padding and guarded local color transfer | [Q9/e7 reader](../../../../researches/Q9/e7/experiment.ipynb), [actual evaluator](../../../../researches/Q9/e7/evaluate.py) | Role-specific same target/budget, per-chart density and sampled mip footprint, same-chart high-surface correspondence/fallback, actual held albedo and ordinary native skin/motion. Color-only evidence; independently test normal/tangent maps when present. |
| Same topology, UVs and weights after a shape edit | `python base/qa/topology_gate.py old.glb new.glb --node NAME --keep TEXCOORD_0` | Exact |

The crossing tools report strict crossings: no clearance, no touching faces, nothing between two steps ([limits](../../../../base/qa/triangle-crossings.md)). Optics seated behind the skin cross it on purpose; compare new pairs, not totals.

## Still your eye

| Step | Why no number settles it |
|---|---|
| Style, appeal, "does it read as this character" | Taste. The numbers only tell you where the model leaves the drawing |
| Where one hair mass ends and the next begins; which lock lies over which | The drawing does not say; decide, then measure the result |
| Wearer's left or right when panels contradict each other | One panel is wrong, and only the design knows which |
| Which source wins on shape when a sheet and a film disagree | A choice: ask once |
| Folds, ridges and soft shading in clay | `mesh_report.py` finds sharp folds only; look at the clay pass |
| Landmarks on a drawing | Pick them by eye, then let the tools do the arithmetic |

## Are the shared tools right?

`python tools/qa/verify_shared_tools.py` runs them next to the archived experiment code they replace and prints every comparison. Archived experiments keep their own copies, because their manifests pin the exact files. For new experiments import [`posed_glb.py`](../../../../base/qa/posed_glb.py) (reads a GLB in any pose) and [`render_views.py`](../../../../base/qa/render_views.py) (rasterizer and cameras) rather than writing another.
