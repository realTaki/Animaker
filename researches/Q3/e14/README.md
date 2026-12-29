# Q3/e14 — Actual independent-lock color identity

Read [experiment.ipynb](experiment.ipynb): single real recolor of actual CC0 Akane hair, explicitly frozen camera/color identity with full occluding context. Mean silhouette IoU 98.33% but direct per-lock macro IoU 24.42%, 3/6 qualification gates pass. No held fit; no art or general robustness claim. Source and generated **rasters** only, no raw meshes/no creator SDK or texture.

To reproduce, first run Q3/e13 `replay.py` with the separately acquired originals. Then `python replay.py --e13-replay /path/to/e13-output --girl-vrm /path/to/GirlA_kemomimi.vrm --akane-patch /path/to/Akane_1.1_patch.zip --repo /your/animake --out /tmp/new-e14`. Uses exact saved image, source and frozen parser; no ImageGen request. Due to local replay adapters, the public prepare script path binding differs only in how the exact audited files are located. `pregen-freeze.sha256` remains the original actual-time manifest, not a replacement backdated to the replay path.

## Matched front-anchor follow-up

`front-anchor/` preserves one actual B call, original input and output, frozen protocol, exact source identity and five unknown-view comparator. A–B direct macro 16.53% → 15.63%; predeclared improvement FAIL, strict qualification FAIL. Supplied front never counted in the unknown comparison. Single executed notebook above includes both arms. To replay after A, `python front-anchor/replay.py --e14-replay /path/to/A-replay --e14-report /path/to/this/e14 --out /tmp/new-B`; no model request.
