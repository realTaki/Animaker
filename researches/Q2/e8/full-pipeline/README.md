# Official full fitted GNM pipeline

The matched private free Kaggle trial uses the original GNM GLR Edge XXS, GMR Large, and official single-image 2,000-step JAX fitting preset. Both arms use two-thread CPU LiteRT predictors and CPU renderer; only the JAX backend changes (CPU vs CUDA on an environment with two Tesla T4 devices). Every actual frontal crop matches the original Cloud input RGB hash. Automatic box detection is a separate diagnostic; both full fits use the same registered face box. The manually observed features measure alignment independently of GLR's target.

| Actual source | CPU fit | CUDA fit | CPU / CUDA | CPU manual error | CUDA manual error |
|---|---:|---:|---:|---:|---:|
| Pilot | 70.74 s | 29.72 s | 2.38× | 62.47 → 64.98 px | 61.18 → 64.98 px |
| Manju | 68.48 s | 26.99 s | 2.54× | 72.58 → 72.87 px | 72.60 → 72.90 px |
| Willow | 68.78 s | 27.26 s | 2.52× | 37.87 → 45.91 px | 42.68 → 45.91 px |

Totals including runtime/dependency setup, source/weight acquisition, initialization, fitting and failed renderer: CPU 274.89 s, CUDA 149.46 s (1.84×); peak host process RSS 7661 / 8867 MiB. The latter is not device VRAM. See exact [CPU receipt](cpu-receipt.json), [CUDA receipt](gpu-receipt.json) and [paired actual projection board](actual-projection-comparison.jpg). Both original render stages failed with FileNotFoundError. The board illustrates real projected sparse points, not shaded geometry. This compares two actual runtime environments, with observed CPU predictor-stage times rather than a GPU predictor comparison.

## Representative render repair

The official default edgeflow texture was omitted from the sparse source acquisition. A narrow renderer-only repair sets `texture=None` and saves candidate geometry before rendering. For Willow, the single-role CPU run completed (176.59 s total, 84.88 s official fitting, 4.49 s rendering), with all 17,821 vertices / 35,324 triangles and parameter arrays saved finite in the private kernel output. The stock official renderer produced a real [fitted mesh overlay](Willow-GNM-actual-render-comparison.jpg), with poor visual alignment to the actual source. The raw saved candidate remains external. The [receipt](cpu-render-repair-receipt.json) and [array/image verification](render-repair-verification.json) capture the actual run. The larger manual error alongside the small detector residual identifies a failure of this specific registration/prediction/realistic-prior route. The independent direct GLR coordinate audit below localizes the largest deviation to the observation targets in this tested crop condition.

[Code and launch procedure](../kaggle/README.md). The paired projection board can be regenerated from exact original private kernel output images and a frozen expanded CPU runner with `present_paired.py --cpu … --gpu … --frozen-runner … --out …`.

## Independent coordinate and detector audit

The [source-only audit](coordinate-audit/audit_prediction.py) reconstructs the exact original official 1.2-expanded ROI, maps the released 729 dense predictions to the same twelve manual sparse features, and checks source RGB equality, barycentric feature indices, inverse affine and independent PnP projection conventions. The affine round trip is within 0.000062 px. Direct official ROI detector errors are 64.98 / 72.50 / 46.08 px for Pilot, Manju and Willow, compared with final fitted errors 64.98 / 72.87 / 45.91 px. Direct detector estimates and final fit agree to 2.14–2.22 px. Mean predicted landmark standard deviations under this ROI are 36.67 / 54.05 / 77.93 px, compared with 1.20 px for the original real-human control (manual error 9.56 px). The raw full-head GLR inputs give 17.11 / 52.44 / 20.87 px. The [aggregate](coordinate-audit/aggregate.json) and [actual reference overlay](coordinate-audit/actual-glr-coordinate-audit.jpg) retain scalar audit evidence and the three user-source rows; the official human control image is omitted from the public figure.

Use crop consistency and uncertainty as practical pre-fit checks before investing in the full optimizer. When source-supported semantic landmarks can be manually qualified, use those correspondences and check actual projected geometry. A single corrected Pilot CPU run with the original full-head ROI is underway; it keeps the same predictor weights and 2,000-step fitter and changes only the common detector/GMR bbox. The separate prospective GPU-only LiteRT probe is also underway.

Replay the direct coordinate audit against the exact original local lightweight run directory and the original downloaded CPU v1 kernel result (external source/video/weights) with `python audit_prediction.py --original ORIGINAL --receipt CPU_OUTPUT --out NEW`, using the original minimal environment plus OpenCV. It reconstructs actual predictions, not a new full fitted mesh.
