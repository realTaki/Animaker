# Q2/e8 supplementary official LiteRT device feasibility

Design only, after original matched full-pipeline runs finish. This probe isolates
official **predictors** GLR Edge XXS and GMR Large, pinned GNM commit
69a73d4e70c0daacdb2af9e71cc8e52260868781; model repository revisions and actual
weight SHA-256 unchanged from the paired runner. It does not execute the JAX
fitter, load full shape parameters, or render with Mitsuba.

One private free Kaggle T4 session; no submission here. CPU (two threads) and
GPU-only (enforce_f32) are serial, fresh subprocesses on the same host and the
same version ai-edge-litert==2.5.0. Keep the original registered Pilot, Manju,
Willow front crop SHA digests and exact 448x448 RGB; any mismatch stops before
inference. Use the exact fixed manually registered boxes with the official model
ROI framing, and the official PinholeIntrinsics.from_image_sizes and crop for
GMR. This is a controlled predictor ROI, not the full run's downstream
landmark-dependent GMR ROI; timings apply only to this matched probe.

For each model/device/role: one first call plus five warm calls. Time separately
model load, first call, predictor wall (including crop and decoder), and exact
official backend invocation (including input/output buffers, NumPy readback).
Keep the actual per-tensor input digests incl names/dtypes/shapes, all repeated
output digests and first-to-last differences. Only compare CPU and GPU speed for
identical exact input tensors, completed arms. Compare GLR source-pixel
coordinates mean Euclidean difference <=0.5 px and max <=2 px as provisional
numeric parity gate, GMR coefficients/axis-angle/translation raw mean/RMSE/max
and allclose(rtol=.01,atol=.01) as numerical screen. Neither establishes true
geometry or aesthetic suitability.

GPU eligibility is stronger than seeing an NVIDIA driver or the model factory
accepting accelerator='gpu': require full non-CPU delegation from real LiteRT
runtime, actual selected adapter log identifying NVIDIA and no software
adapter, plus observed VRAM allocation increase. Keep actual delegation metrics,
selected adapter lines, GPU UUID/name/driver, Vulkan summary if preinstalled,
one-second nvidia-smi memory/utilization samples summarized as host-side
peaks (not process-exact or idle-subtracted benchmark). If logs/hardware
observation absent, report hardware unconfirmed; explicit failures or
unsupported operations are valid outcomes; no CPU fallback in the GPU arm.
NVIDIA driver presence alone does not certify device. Fixed CPU arm first per
model; runtime order confounding possible, report cold and warm separately.

Each model worker has fixed ceiling GLR 300 s / GMR 600 s (30 min total
across four workers if all timed out), remain free, dependency setup <=900 s,
source acquisition recorded separately. Both official weights fetched once
per probe if not already present with exact pinned checksum. No full refit,
no separate renderer, no user-model data, no extra public dataset or gated
terms. GPU session metadata is a proposed private kernel, not submitted.
Source syntax compiled and official API/option calls inspected; no actual
predictor execution or claimed GPU result as of this draft.
