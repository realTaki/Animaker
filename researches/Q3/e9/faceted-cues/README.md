# Q3/e9 phase II — Can faceted display expose editable strip cues?

**Strict negative for a generic flat-shaded view as a superior visual rail detector.** The same actual native hair mesh viewed in flat shading did not improve visible rail/width evidence relative to smooth shading. A supplied actual wireframe exposes much more native edge information but also many nonsemantic edges. For one of two actual roles, both-endpoint visibility is too rare to qualify width generalization.

![Actual fixed views and held metrics](actual-faceted-results.jpg)

## Exact comparison

The user's HINOKA reference motivated examining apparent long facet bands, paired visible rails and section turns. The actual comparison uses the existing e9 Willow G42 and Manju R85 native whole physical hair/head assemblies, not the HINOKA asset. Each has three preselected real native locks (long, central, cowlick) whose indexed 12-point section layout is known from e9; no new download or synthetic geometry. All vertices, directed triangles, part occluders, cameras, neutral albedo and light are identical across arms.

- Smooth: area-weighted geometric vertex normals, recalculated from actual native indexed triangles (not authored shader normals).
- Flat: exact same triangles and visibility, geometric facet normals.
- Wire: exact same flat shading plus visible actual triangle-edge strokes; includes diagonals and nonsemantic edges. Not an inferred quad topology or an image-to-mesh output.

The renderer is deterministic orthographic software raster, not stock GPU PBR or a hand-drawn proxy. Whole source geometry supplies a shared known framing gauge; the RGB-only Canny algorithm receives no lock identity, depth or native coordinates. The evaluator separately knows exact projected rail and ring samples and continuous frontmost depth against all real source occluders. Same RGB detector (Gaussian sigma .55, high/low threshold 96/48) for all arms; 48/96 selected from the five declared pairs based on equal-weight smooth+flat training rail/precision F1 per role, then frozen before eight distinct actual held cameras. Wire was not used to select the threshold. This is not a human blind annotation or a broad proof all image-processing/ML detectors fail.

## Held results

| Role | Display | Visible rail recall | Rail precision in known visible-lock ROI | Both-endpoint width support | True row support |
|---|---|---:|---:|---:|---:|
| Willow | Smooth | 94.26% | 58.84% | 42/44 | 41/80 |
| Willow | Flat | 80.91% | 65.23% | 40/44 | 33/80 |
| Willow | Wire | 95.84% | 27.50% | 44/44 | 79/80 |
| Manju | Smooth | 97.55% | 46.42% | 1/1 | 27/30 |
| Manju | Flat | 93.46% | 46.17% | 1/1 | 27/30 |
| Manju | Wire | 97.14% | 31.10% | 1/1 | 29/30 |

Actual source rail visibility by projected sample: Willow 59.61%, Manju 11.80%. True width pairs eligible (both endpoints visible, projected width >=4px) are 44/96 vs 1/96 respectively. The chosen Manju locks are largely occluded and in a dense layered groom; **abstain** on the width claim, not infer those hidden structures from the 100% support rate over one test. Conditional pair coverage uses oracle projected location to match two distinct RGB edge pixels within 2 px; neither automatic pair identity nor recovered head-relative 3D or occluded width is shown. Among 40 common Willow supported stations, actual width MAE .493→.464 px and center MAE .340→.339 px; localization is good when both cues visible, but coverage gets worse. A matched visible rail point does not uniquely identify which structure generated the edge. The rail precision is deliberately conditional on a known visible-lock ROI. Other valid hair ridges/rows/diagonals are not counted as true rail detections; nearby class masks may overlap. The wire highly exposes native rows (Willow circumference recall 95.90%, other longitudinal 95.73%, diagonals 95.46%), hence its low semantic selectivity is not unexpected.

The predeclared narrow flat-over-smooth hypothesis needs adequate visibility, >=10pp rail-recall gain with no >3pp precision loss, >=10pp paired width coverage gain, and no >2px common width/center error regression, on **both** roles. Willow qualified visibility, precision and common localization (3/5 total), fails recall and width coverage gain. Manju does not qualify support, so all four downstream role gates fail qualification rather than support an absence of possible information. No retune or alternate display after held.

![Actual selected native rails and row truth overlays, held source renders](actual-held-faceted-comparison.jpg)

In the actual visual comparison, smooth shading reveals some Willow long coherent edge seams more clearly; flat facets give separate face/section shading bands but can suppress strong longitudinal cue. The raw wire grid is often dense and needs semantic row/rail grouping rather than every diagonal becoming a guide. On Manju several nominated locks are physically behind other hair; the visible overlay is sparse, even though the complete hairstyle is visible. This explains why one perspective cannot establish hidden strips or actual piece count.

**Practical guidance:** use smooth pictures and flat/clay views as complementary observations, prioritize actual supplied wire for native section orientation or topology reference, and select stable visible root–tip/rail landmarks across independently registered views. Keep true visibility and uncertainty explicit. A faceted screenshot is not a reliable replacement for semantic identification, rotation views, root/volume constraints, physical clearance, or held reconstruction validation. This phase does not change original e9 Phase I or any role model.

## Reproduction

Same original e9 external native source under the e9 run directory; all source manifest hashes in `config.json`. Recreate original e9 prepare if exact native eligible source is not already present. It includes actual private source arrays and original e9 config/result; these are not redistributed. Run the following in a fresh copy with the immutable source config and prereg files, on PHX ARM64 or a compatible CPU with g++17, Python3.14.4, NumPy2.3.5, SciPy1.17.0, OpenCV4.11.0, Pillow13.0.0.

```sh
sha256sum -c prereg.sha256
python study.py training --source /path/to/exact/e9/run
python study.py choose   --source /path/to/exact/e9/run
# Check training-only threshold-freeze.json and hash before held.
python study.py held     --source /path/to/exact/e9/run
python study.py score    --source /path/to/exact/e9/run
python report.py
```

Exact prereg digest ea6ced03c473e1543e6d3779cd5e650c6ef4e4394adeca62ecead944d0628001; threshold freeze 62deef9b46b5b27a46beab0c87268bad4672a3fe85cf55094bfcc3e73ad74400; final result 40f51b264b87779f870daae9fef5d32aee217c8d99be79f4ea2ae0c33139a8cc. The two presentation boards are from exact held screenshots (no generator or recreated art). Timing: all training capture 5.23s, training selection 10.53s, held capture 3.37s, held score 1.69s wall command times, not a full model-building cost. Original raw RGB/edge/visibility and truth arrays remain in isolated PHX study; canonical source-safe archive needs only exact aggregate rows, camera/source/receipt hashes, scripts and two real diagnostic figures. No new model or official result was silently substituted.
