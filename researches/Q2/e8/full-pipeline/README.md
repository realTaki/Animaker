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

Use crop consistency and uncertainty as practical pre-fit checks before investing in the full optimizer. When source-supported semantic landmarks can be manually qualified, use those correspondences and check actual projected geometry. The single corrected Pilot CPU run below tests the original full-head ROI with the same predictor weights and 2,000-step fitter; the common detector/GMR bbox is the only scientific intervention. The separate bounded GPU-only LiteRT predictor probe is completed below.

Replay the direct coordinate audit against the exact original local lightweight run directory and the original downloaded CPU v1 kernel result (external source/video/weights) with `python audit_prediction.py --original ORIGINAL --receipt CPU_OUTPUT --out NEW`, using the original minimal environment plus OpenCV. It reconstructs actual predictions, not a new full fitted mesh.

## Single Pilot full-head ROI correction

The original input video frame and 448×448 source RGB were identical to v1. The original GLR internal square was 280.8 pixels at (85.1,175.4), then resized to 448 and padded below the original image; the source left much of the skull outside its computed region. The revised pre-expansion box yields an exact 448 square at origin (0,0) after official 1.2 expansion. The local independent OpenCV reconstruction matches the actual old crop RGB hash; the direct full-head predictor reproduces all 729 actual Kaggle saved target points with 0.000040 px mean difference and 0.000184 px maximum coordinate difference. The final sparse manual error falls from 64.98 to 17.32 px (73.3%); after corrected initialization at 19.87 px, the final detector target residual is 1.485 px. The stock corrected render is materially better registered but remains a realistic human head with unsuitable stylized eye, nose, mouth and ear proportions.

Actual representative timing: CPU GLR 0.146 s, GMR 3.108 s, official 2,000-step optimization 71.209 s, stock render 3.944 s; whole setup and run 131.965 s; peak host RSS 7297 MiB. All 17,821 vertices / 35,324 triangles and parameters are finite and retained in the private original output. See [actual crop/target/render board](Pilot-GNM-full-head-actual-comparison.jpg), [receipt](pilot-full-head-receipt.json) and [independent verification](pilot-full-head-verification.json). The prior paired v1 receipts remain the measured CPU/CUDA evidence. We did not rerun the other two roles after the crop correction.

Reproduce the independent actual visual and direct-target audit using `verify_pilot_full_head.py --original ORIGINAL --old CPU_V1 --corrected CPU_V3 --coordinate-audit coordinate-audit/aggregate.json --out NEW`, with the same local GLR and official shape source environment plus OpenCV, and original private saved output files. The notebook uses only source-free receipts and the ordinary rendered comparison.

## Predictor device feasibility (distinct from the CUDA fitter)

The separate free private Kaggle environment reports two Tesla T4 devices and runs LiteRT 2.5.0. Its two-thread CPU arms complete all three same actual registered inputs, with one cold and five warm predictor wall timings per input. GPU-only F32 creation fails for **both** GLR and GMR. Actual logs report Vulkan driver incompatibility and no WebGPU adapter. No GPU inference call completed, no selected NVIDIA adapter or VRAM increase was observed, and the experiment refused fallback. This is a specific environment/runtime limitation, not a claim that the released model can never use a GPU.

| Predictor (same host, CPU) | Load | Pilot warm | Manju warm | Willow warm |
|---|---:|---:|---:|---:|
| GLR Edge XXS | 0.120 s | 65.35 ms | 69.38 ms | 70.76 ms |
| GMR Large | 4.544 s | 1.355 s | 1.349 s | 1.437 s |

The probe uses fixed manually registered model ROIs and native preprocessing. This is distinct from the full pipeline's actual landmark-dependent GMR ROI. The complete run takes 67.90 s, including setup/weight transfer and all attempts. Independent readback verifies six CPU private prediction archives and all six repeated output tensor hashes per actual model/input exactly, finite outputs and both actual GPU failure logs. CUDA speedup/parity for the predictors is unmeasured. [Public result](litert-probe-result.json) aliases only ephemeral device UUIDs; [owner verification](litert-probe-owner-audit.json) includes the exact original receipt/log hashes and error extracts. [Frozen probe source and protocol](../kaggle/gpu-predictor-probe-protocol.md).
