# Willow — continuous face and semantic openings

This modeling study builds an original continuous head and neck first, then derives the local feature regions directly from its physical faces. The shared carrier gives features a coherent rest shape and lets a local edit preserve the rest of the skin.

| Stage | Actual engineering result |
|---|---|
| Whole-form carrier, followed by macro and local contour adjustments | 931 vertices / 1,830 triangles, continuous welded skin with a 30-edge neck interface |
| Two physical eye apertures | 1,784 original triangles retained; 46 cut; all retained positions and authored normals exact; two 35-edge opening loops |
| Lid ring, sclera and iris | Seated against the actual aperture; 1,174 welded vertices / 2,316 physical triangles; zero measured strict crossings |
| Ears and recessed mouth | 1,822 prior skin triangles and all six optical parts retained exactly; each attached pinna has a 36-edge root, mouth root 26 edges |
| Combined assembly | 1,648 welded vertices / 3,264 physical triangles, 406 pigment triangles, neck interface as the only physical boundary; zero measured strict crossings, exact ordinary GLTFLoader readback of all 15 component P/N/I/UV arrays |

The original face curve and silhouette are informed by six registered Willow bald-head source frames, with estimated camera directions. These are genuine AI reference observations rather than calibrated ground-truth scans. The retained-facet result demonstrates a construction method; visible ear placement, eye appearance and the whole face still need aesthetic refinement, and motion deserves its own evaluation. The production task entry remains the existing Willow model.

## Replay the geometry

The [source lineage](source-lineage.json) maps the original local study checkpoint to this source-only implementation. Eight original Python drivers accept an optional output location; their geometric operations remain unchanged. The [actual receipt](actual-receipt.json) records all six original GLB SHA-256 values, original actual viewer and diagnostic receipts, and the independent exact geometry replay.

From the repository root, with Node, the pinned npm dependencies installed, and Python with NumPy, SciPy and Pillow:

```sh
# Exact replay: supply the six registered source-bare-{0,50,80,140,190,210}.jpg files.
python tasks/willow/studies/semantic-face-patch/run.py \
  --source-crops /path/to/registered-crops --out /path/to/new-study-output

# Alternatively, register fresh crops directly from the official task input.
# This adds OpenCV and produces a new observed-pixel registration.
python tasks/willow/studies/semantic-face-patch/run.py \
  --video tasks/willow/inputs/turntables/willow-gemini-turntable-silent.mp4 \
  --out /path/to/new-video-study-output
```

The historical crop adapter checks each of the six exact JPEG hashes. The fresh-video route checks the original video hash and uses the same selected frame indices and explicit registration at the new decoder/resampler; its crop hashes differ from the historical JPEGs and its outputs are a new observation run. Each invocation produces a new geometry/output report directory, including the six GLBs and replay-summary.json. The exact-crop replay passed all six historical byte hashes on an independent PHX run.

## Read the model

- Inspect the base in clay and wireframe before extracting the eye openings.
- Compare the local eye/optical/mouth/ear geometry against the shared physical skin and its real facet/tangent transitions. Retained buffer normals, shared incidence and strict geometry provide complementary evidence.
- For ordinary visual comparisons, the included `continuous-base-view.ts`, `continuous-eye-view.ts` and `continuous-optics-view.ts` render standard GLTFLoader scenes. Bundle the appropriate viewer with the repository's esbuild, provide the generated camera JSON, mesh JSON and base64 GLB in its `cameras`, `cage` and `base` script elements, and capture the 1680 × 1400 canvas. The corresponding `*-report.py` scripts compare the actual pixels and loader geometry using `ANIMAKE_WILLOW_STUDY_DIR` set to the generated output directory. This is a separate visual step from the six-export replay.

See the [face topology workflow](../../../../skills/design-to-3d/references/topology-and-deformation.md#from-block-to-moving-apertures) for the reusable method. The role study retains original source and compact evidence; produce model and visual artifacts in your chosen output directory.

## Fixed skin appearance

The same exact final physical carrier is the input to [Q10/e1](../../../../researches/Q10/e1/experiment.ipynb). Its five additional source files fit and bake the editable skin pigment field and compare ordinary viewer output; the experiment keeps physical geometry and all unaffected materials unchanged. The notebook contains the actual appearance evidence and optional replay entry.

## Orbital depth: match the feature and the surrounding shape

The [actual comparison](actual-orbital-comparison.jpg) shows a useful role-modeling diagnosis. Fit the pupil-center target using the registered source cameras, then evaluate the actual orbital surface, iris visibility and neighboring contours. The two sequential correction variants use the same source goal; their support fields and optical cups differ together.

| Actual same-camera diagnostic | Original | Local depth plateau + separate cup | Broad continuous carrier + re-cut pigment |
|---|---:|---:|---:|
| Pupil center X mean absolute error | 4.861 px | 0.851 px | 0.853 px |
| Physical dihedral P95 on the same 560 anterior edges | 19.16° | 22.49° | 20.89° |
| Edges increasing more than 10° | — | 38 | 0 |
| Orbital-skin physical dihedral P95 | 12.07° | 14.92° | 9.49° |

The local plateau creates a visibly squared eye recess, despite its good center fit. The broad shape retains the actual 1,648-vertex / 3,264-triangle physical assembly and improves the orbital transition; the oblique contour and temple still need attention. Re-cut the existing pigment boundaries on the new physical parent facets after the broad edit: the combined 2,149-vertex / 4,000-triangle output had zero measured strict crossings. Separate ear-pigment fitting also improves observed ear color while retaining geometry. Keep these as role-study evidence toward the artistic target, not a matched causal comparison of the two changed controls.

The [aggregate receipt](orbital-role-receipt.json), [source lineage](orbital-role-lineage.json), and [replay receipt](orbital-role-replay.json) preserve the actual evidence. After reproducing the exact historical continuous face and Q10/e1 output (including the source-view capture), regenerate the four geometry/export candidates in a fresh directory:

```sh
python tasks/willow/studies/semantic-face-patch/replay-orbital.py \
  --previous-output /path/to/exact-prior-role-and-q10-output \
  --out /path/to/new-orbital-study
```

The runner checks 19 historical input hashes, and both independent source replays matched all four original GLB byte hashes. The linked comparison uses the original actual source and clay/stock-loader screenshots.

## Coupled jaw and ear refinement

Refine the continuous carrier with a broad directional shape guide, then check local jaw-to-neck and ear transitions against the same actual source views. The [current comparison](actual-current-head-comparison.jpg) shows the retained original, a rejected local jaw edit and the coupled jaw/clearance-ear result. The coarse half-turn guide from [Q7/e3](../../../../researches/Q7/e3/) informs the lower-face shape; its source camera remains approximate.

The six-view lower-contour mean error improves from 2.199 to 1.937 px on the coupled carrier, while the near-profile chin-to-throat transition still needs work. The selected ear refinement keeps the shared physical attachment and all other face parts intact. The merged current head (00f8b9b) retains 1,648 welded vertices, 3,264 physical triangles and zero measured strict crossings. It is a provisional artistic candidate and is the exact head used in the latest G21 groom comparison.

See the [actual receipt](jaw-role-receipt.json), [source lineage](jaw-role-lineage.json) and [replay receipt](jaw-role-replay.json). Replay from the prior exact orbital and appearance outputs, with the current Q7/e3 source available:

```sh
python tasks/willow/studies/semantic-face-patch/replay-head-refinement.py \
  --previous-output /path/to/exact-prior-role-output \
  --q7-root . --out /path/to/new-head-refinement
```

The independent geometry replay reproduces all four original GLBs byte for byte, the frozen Q7 guide and the actual region check; the retained visual board uses the original capture.
