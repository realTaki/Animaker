# Q4/e3 follow-up: isolated upper dental-arch surface

This is one frozen negative follow-up to the original physical oral module/jaw study, not a new experiment ID or replacement for its original results. The actual verified source is the [PerfectSyncSample / VRoid PS_Female](https://github.com/hinzka/52blendshapes-for-VRoid-face/blob/756f5abab7d2295ad5b5dbc2cd86972c388c48d2/VRoid_V110_Female_v1.1.3.vrm) created by Hinzka. The [author's pinned usage terms](https://github.com/hinzka/52blendshapes-for-VRoid-face/blob/756f5abab7d2295ad5b5dbc2cd86972c388c48d2/README.md) permit research/private use while requiring third-party rights compliance; the embedded VRM says Redistribution_Prohibited and [pixiv's guidelines](https://vroid.com/en/studio/guidelines) reserve rights in preset meshes. The exact source must be privately acquired by an authorized researcher, not bundled. No donor texture, mesh, image, normal map, mask, positional array, or derivative preset is included here. The candidate-only board shows entirely original parametric output.

## Actual finding (strict 4/8 fail)

Source examination found independent cavity (257 welded vertices / 480 triangles), tongue (237/448), upper arch (213/384) and lower arch (213/384), confirmed by selective native morphs. TongueOut moves only the tongue; upper/lower dental morph controls affect their respective arch exclusively. The teeth are a **single continuous surface per arch**, with real crown protrusion but no independent full teeth/roots. Source native jaw opening often hides the arch behind lips. The problem is therefore the isolated neutral **upper dental arch**, not individual tooth reconstruction, whole mouth articulation or identity transfer.

Both A (three calibrated contours) and B (same plus actual angle-weighted geometric normal maps) are original 225V/384T open lofts. Both use the same 16 parameters and 577 fixed objective calls; neither fits source vertices or uses held observations. Six novel camera pairs provide the actual held metrics. A→B mean IoU 0.78323→0.80590; source-support coverage 0.91325→0.96792; frontmost common-pixel depth MAE 1.87196→1.34087 mm (28.37% lower); normal-angle MAE 23.72835→20.38749 degrees (14.08% lower, below the predeclared 15% gain); true symmetric sampled surface RMS 1.30609→1.94876 mm (49.21% worse). Both exports have one regular open boundary, Euler1, no nonmanifold/degenerate/orientation errors or tested strict self-crossings. B rear/occlusal (140°/-55°) IoU 0.5948 vs A 0.6924, a clear failure. Actual held source privately inspected: both capture the broad U-arch, B over-thickens the rear bite surface and loses source's thinner arch and terminal shape. Visibility-weighted normals can reduce observable depth residual while making unwitnessed or back-facing shape worse. This is a single ideal known-normal upper-bound test, not evidence for unreliable AI normal maps or for full teeth.

Primary gates G1/2/3/6 true; G4/5/7/8 false. No visual acceptance or new fitting. Source geometry remains external and a distinct multi-role dental-preset study remains open.

## Reproduce (external authorized input and output)

Use Python with NumPy, SciPy, Pillow, and a C++ compiler; original PHX uses Python 3.14.4 and aarch64. The canonical Q2/e6 inspect_vrm.py supplies native source decoding (PYTHONPATH pointing to that existing directory). GATE is the canonical strict crossing gate pinned by config.json. Run only in a separate private work directory; all source-generated observation arrays and donor screenshots remain external. The following example starts in this source directory, where WORK does not already exist.

    sha256sum -c protocol.sha256
    sha256sum -c code.sha256
    mkdir "$WORK"
    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONPATH=/path/to/animake/researches/Q2/e6
    nice -n 15 g++ -O2 -std=c++11 -shared -fPIC raster.cpp -o "$WORK/raster.so"
    nice -n 15 python qualify.py --source "$VRM" --out "$WORK/qualification"
    nice -n 15 python source_observe.py --source "$VRM" --out "$WORK/train" --raster "$WORK/raster.so"
    nice -n 15 python fit.py --train "$WORK/train" --out "$WORK/fit" --raster "$WORK/raster.so"
    nice -n 15 python serialize_recovery.py --source "$VRM" --train "$WORK/train" --fit "$WORK/fit" --out "$WORK/eval" --raster "$WORK/raster.so" --gate "$GATE"
    nice -n 15 python verify_readback.py --source "$VRM" --train "$WORK/train" --fit "$WORK/fit" --result "$WORK/eval/result.json" --out "$WORK/verify.json"

Actual locked algorithm source/config manifest is code.sha256; source/native metadata and per-component aggregate counts are results/qualification-aggregate.json. results/result-raw.json is the measured frozen receipt. The original evaluator completed render but failed JSON serialization on a numpy int64 orientation count; serialize_recovery.py changed only the serializer and replayed the exact same locked evaluator and candidate GLBs. Both privately stored output boards were byte-identical to the first run. results/result-reported.json fixes only displayed physical bounds and area units (evaluation used mm while helper expected m, hence x1000/x1e6). Original raw receipt, all gate/fit/shape metrics and image hashes are unchanged. results/readback-verification.json independently implements another matrix-inverse raster, same-author not independent external reviewer: 3 training masks exact, normal max discrepancy 5.6e-16; all 12 held count/IoU/depth/normal means exact to 3.6e-14. Independent external review pending.

Only observational donor lineage hashes, compact numerical receipt and candidate-generated images are delivered. No raw model, licensed asset or donor screenshot. Original source code and original frozen config are preserved; reporting/serialization/readback scripts were added after freeze without any new fit.


### Independent integration review
The [project lead read-only verification](independent-qa.json) checks actual source/freeze/candidate identities, binary topology, all12 held pixel-count arithmetic, primary gate metrics and the actual original-only board. It is distinct from the same-author alternate raster check; no new independent sampled RMS fit was performed. Strict 4/8 reject unchanged. Read the same [canonical Q4/e3 notebook](../experiment.ipynb); no second reader.
