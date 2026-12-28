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
