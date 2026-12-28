# Q2/e9 — Normal-map integration for an actual anime face

Open [the single current experiment notebook](experiment.ipynb) for the results, actual comparison board, and runnable readback. This is an independently checked, controlled test on one existing private HJT Lumine game mesh. It proceeds from exact geometric-normal and authored shading-normal controls, to one actual ImageGen prediction, to the two conditionally authorized oblique predictions. It keeps all earlier candidate locks, no regenerated inputs or retuned parameters.

**Finding:** normal estimates add meaningful visible depth relief to silhouette reconstruction when discontinuities are handled explicitly. The actual generated cues improved observed/near-held depth MAE, but layer placement and hidden geometry remain unresolved; the outputs are dense 2.5D visible-surface point estimates, not a closed or editable production head.

| Stage | Strongest silhouette MAE (mm) | True split-normal MAE | Generated split-normal MAE | Predeclared gates |
|---|---:|---:|---:|---:|
| Exact normals, 3 observed cameras | 15.315 | 3.723 | — | 5/5 across observed and held |
| Exact normals, near/mixed held, common 5-arm support | 16.238 | 4.066 | — | |
| One actual generated front, observed | 16.631 | 5.201 | 12.337 | 6/6 |
| One-front reconstruction, near/mixed held | 17.833 | 2.720 | 11.542 | |
| Three actual generated maps, observed | 15.315 | 3.723 | 11.287 | 10/10 |
| Three-view reconstruction, near/mixed held, common 6-arm support | 16.225 | 3.992 | 9.225 | |

All three actual generated maps selected exact identity registration, IoU 0.994/0.989/0.984, valid normal fraction 0.981/0.986/0.992, actual source geometric-normal angular MAE 17.05°/17.20°/16.77°. The 3-view AI near/mixed held common-support depth error is 43.1% below silhouette front, with 94.49% vs 97.01% true coverage (loss 2.52pp, just inside preregistered three-point gate), and 6.27% vs 8.49% overdraw. The 5-arm and 6-arm held domain differ; these rows are separate within-stage fair comparisons, not exact same-pixel cross-stage contrasts. The previously exposed cameras are controlled pose holdouts, not a novel-subject or untouched-test-set guarantee.

Unsplit exact normals produce 23.69 mm observed depth error, worse than silhouette (15.31 mm). Oracle semantic/normal-jump splitting substantially helps. Oracle component-depth shift after fitting (evaluation only) reveals some excellent *relative* shape recovery, e.g. front split geometric normal 0.416 mm relative median-shift depth error vs 5.201 mm absolute. Absolute front optical components/neck still deviate, oblique iris/EyeStar can be 27–31 mm away; split cross-layer steps remain wrong. The actual board shows seams, disconnected/dotted held projections, distorted optics, and front-view cue bias. Three-view fusion is only point backprojection/splatting, not a coherent meshed or rigged head. The independent reviewer verified all source/observation/candidate hashes and all true 3 observed/9 held camera errors for both five-arm and six-arm studies, all one-front/4 held measures, generated identity registration arrays and all gates via independently implemented indexed z-max raster. Reviewer additionally judged visible artifacts.

## Inputs, permissions and prior art

Source: [HJT Lumine catalog #10000007](https://hjtstudio.com/gi/10000007), [publisher/source attribution](https://hjtstudio.com/sources), actual prior diagnostic [project HJT metadata](../../../references/hjt/). Existing authorized private technical inspection used the original 1,217,168-byte FBX, source asset digest in config. Original game assets remain private; their redistribution/training rights were not established. The three public experiment inputs are **newly generated** RGB normal-map estimates from independently supplied ordinary source screenshots, not original source textures/normal maps. Both true normal modes, all true semantic masks, source coordinates and metric depth evaluations were acquired privately. This study deliberately keeps calibrated cameras, observed source mask and oracle semantic labels fixed so the manipulated cue is normal-field availability/quality. AI segmentation, AI camera estimation, coherent cross-view fusion, back surfaces and retopology are further work. A normal field determines gradient, not absolute component position.

Primary methods:
* [Normal Integration: A Survey](https://arxiv.org/abs/1709.05940)
* [Variational Methods for Normal Integration](https://arxiv.org/abs/1709.05965)
* [Bilateral Normal Integration](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/3202_ECCV_2022_paper.php) · [implementation](https://github.com/xucao-42/bilateral_normal_integration)
* [SuperNormal, CVPR 2024](https://arxiv.org/abs/2312.04803) · [implementation](https://github.com/CyberAgentAILab/SuperNormal)

These establish Poisson/free-boundary, discontinuity-aware and learned multi-view reconstruction precedents. Q2/e9 is a simple independently implemented weighted graph least-squares integration with exact/split cues and silhouette-constrained gauge; not a reproduction of the bilateral solver or neural SDF.

## Exact private data acquisition and replay

Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0; CPU only. Source original Blender 4.3.2 native importer. Source-acquisition is reproducible without publishing original assets. Acquire the exact original FBX privately from the permitted normal HJT download flow, with no other material/texture needed; verify SHA256 as recorded in config. Put the two provided original native-import scripts alongside that local FBX named Lumine-default-mesh.fbx in an authorized external private directory, then use:

```sh
blender -b -t 1 --python "$PRIVATE/read-fbx.py"
blender -b -t 1 --python "$PRIVATE/read-normals.py"
python source-acquisition/build_subset.py --arrays "$PRIVATE/private-inspection-with-normals.json" --output "$PRIVATE/private-head-subset-source-PI.npz"
python source-acquisition/render_input_rgb.py --source "$PRIVATE/private-head-subset-source-PI.npz" --output "$PRIVATE/source-rgb-new"
```

The original native Blender-corner-normal arrays digest is verified; the author actually reproduced the exact 4,190V/5,633T subset NPZ SHA e3e750f... **and all three original RGB PNG hashes**, byte-exact, using the existing native-import arrays. Standalone new Blender import was not rerun. The original full HJT camera receipt is metadata only, with calibration, component counts and hashes, not raw source data. Full replay requires that exact external source file.

From this experiment root, use a fresh external private directory for all outputs. The files already committed contain only aggregate receipts and generated AI inputs; keep acquired source, masks, source normal/depth observations, predicted normal decoded arrays and candidate point fields in the external private directory.

```sh
python prepare.py --source "$PRIVATE/private-head-subset-source-PI.npz" --camera-receipt source-acquisition/camera-and-source-receipt.json --output "$RUN/private-dataset"
python fit.py --observations "$RUN/private-dataset/observations" --output "$RUN/private-frozen"
python evaluate.py --dataset "$RUN/private-dataset" --frozen "$RUN/private-frozen" --output "$RUN/results"
python ai-stage/fit_predicted.py --generated inputs/normal-yaw000.png --observations "$RUN/private-dataset/observations" --output "$RUN/ai-stage/private-frozen"
python ai-stage/evaluate_predicted.py --generated inputs/normal-yaw000.png --dataset "$RUN/private-dataset" --oracle-frozen "$RUN/private-frozen" --predicted-frozen "$RUN/ai-stage/private-frozen" --output "$RUN/ai-stage/results"
python ai-multiview/fit_multiview.py --positive inputs/normal-yaw-p045.png --negative inputs/normal-yaw-m045.png --front-frozen "$RUN/ai-stage/private-frozen" --observations "$RUN/private-dataset/observations" --output "$RUN/ai-multiview/private-frozen"
python ai-multiview/evaluate_multiview.py --dataset "$RUN/private-dataset" --oracle-frozen "$RUN/private-frozen" --front-frozen "$RUN/ai-stage/private-frozen" --multi-frozen "$RUN/ai-multiview/private-frozen" --generated-front inputs/normal-yaw000.png --generated-positive inputs/normal-yaw-p045.png --generated-negative inputs/normal-yaw-m045.png --output "$RUN/ai-multiview/results"
```

The author's exact source-only 42-file handoff manifest SHA256 was `eb33a6d02390b07650151f4878bd061375e9879e6a4e43f8279368f667180ce6`; its acquired code, original locked inputs, result receipts, and combined actual image were verified byte-for-byte. The maintained notebook and README are edited in place; the directory manifest records the current files. Source locks and original aggregate receipts document the actual run; numeric candidate arrays should match, runtime fields and run JSON whole-file digests may differ. The final summary board was produced by summary_board.py from the exact original result screenshot tiles of the three runs; it is retained as the single current comparison figure. That script can be copied to the private replay run root to create a fresh copy from the same actual output layout. Raw HJT or source truth arrays are not included. Source code is independently authored (native Blender import and scientific Python numerical libraries); preserve upstream source/license boundaries.

## Next decision (after verified stage)

Use a surface normal field as an auxiliary **local geometry constraint** alongside calibrated silhouette and trustworthy semantic tracks, split actual depth discontinuities and anchor layer offsets using real correspondences or independent depth evidence before fusing. Fit a coherent editable low-poly control mesh to reliable cues rather than exporting disconnected point splats. Further work should evaluate predicted rather than oracle segmentation/cameras, new independent reference roles and actual surface-layer gauge joint optimization. The positive evidence is for visible-relief recovery under the tested oracle support, rather than a complete editable character reconstruction.
