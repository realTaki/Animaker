# Matched free Kaggle full-pipeline arm

The matched private trials use the pinned Google GNM source and head, GLR Edge XXS, and GMR Large weights. The same three real frontal task crops are regenerated from their public source videos, and RGB hashes are reported. Both arms use CPU LiteRT GLR/GMR (two threads) with the official single-image 2,000-step fitter. The comparison changes the JAX backend from CPU to CUDA; it does not assume GPU LiteRT support. The automatic box detector is measured separately, while both full fits use the same registered manual face box. Logs distinguish load, inference, initialization, optimization, rendering and total time. The original cloud lightweight trial is separate from this pipeline.

Replace the two template markers with `repr('cpu')` or `repr('gpu')` (replacing the quoted mode marker) and the Python representation of the rows in `inputs.json`, respectively. The generated source SHA values and private kernel metadata digests at launch are recorded in `launch.sha256`. Use a private free Kaggle script/notebook with internet access and explicitly choose the desired accelerator. The script requires Python 3.12+ and retains the Kaggle image's available JAX accelerator runtime, records dependency versions and checks the actual backend. It stores weights separately in temporary runtime storage.

## Representative stock render repair

`trial-render-repair.py` uses the same pinned source and predictor/fitter setup. Expand its input marker to the single Willow row from `inputs.json` and its mode marker to CPU, retaining the exact 2,000 steps. It saves the actual shape and parameter arrays in the private run before rendering and sets the official mesh renderer's texture option to None. `cpu-repair-launch.sha256` and the UTC lock record the submitted source. See the actual measured [repair result](../full-pipeline/README.md).

A separate bounded GPU-only prediction feasibility test evaluates the LiteRT device rather than repeating the full matched fit.

The single Pilot bbox intervention uses `trial-pilot-full-head.py`: expansion 1.2 of a centered pre-expansion square of length 373.3333 yields the exact original 448-square GLR ROI (float32 scale 1/origin 0). Expand the input marker to the one Pilot row; the common GMR bbox also changes. All other fitting settings are preserved. The completed actual run keeps all 729 dense targets and fitted geometry before rendering, and its verified result is linked in the [full-pipeline study](../full-pipeline/README.md). Source/launch hashes and UTC are retained.

[GPU predictor-only protocol](gpu-predictor-probe-protocol.md) and [runner](gpu-predictor-probe.py) compare CPU vs requested full GPU LiteRT delegation on actual pinned inputs, with device and output parity checks. This isolated feasibility test has no JAX fitting or renderer timing. Its actual result is pending.
