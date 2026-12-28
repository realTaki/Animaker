# Anime-specific landmark observations

This measured observation-only alternative uses hysts' official [anime-face-detector source](https://github.com/hysts/anime-face-detector/tree/98a9fb480fa04bdd96acbe4d98da191a898267f3) and [HRNetV2-W18 safetensors weights](https://huggingface.co/hysts/anime-face-detector/tree/9b3435248b26aeb82e2a8578fe9d86d5d57158af), 38,917,560 bytes and 9,643,558 parameters. Source/model are MIT; included OpenMMLab vendor components are Apache 2.0. Weight and external source identities are in [acquisition.json](acquisition.json); only our observation scripts and actual numeric/display evidence are stored here. Input is an externally provided face box and actual 448×448 role crop, using native 256×256 preprocessing, flip testing and DARK decode. The same twelve previously marked screen-space features map to the official 28-feature diagram before prediction.

## Frontal, actual same three source views

| Actual source | Prior GLR full-head MAE | Anime HRNet MAE | Labels ≤10px | Median warm CPU |
|---|---:|---:|---:|---:|
| Pilot | 17.11 px | 3.18 px | 12/12 | 0.722 s |
| Manju | 52.44 px | 4.88 px | 12/12 | 0.503 s |
| Willow | 20.87 px | 6.04 px | 9/12 | 0.856 s |

All three pass the predeclared observation gate, not a geometry/pose or automatic detection test. The prior real-human numeric control yields 8.89 px; its image is omitted from the public board. Measured cold model load 0.445s, CPU two threads, process peak 327MiB. The HRNet and GLR models have different native crop transforms; this is an actual observation solution comparison rather than a decomposition of network architecture versus preprocessing. Raw heatmap peaks are not calibrated uncertainty.

![Actual front observation comparison](actual-anime-landmark-comparison.jpg)

## Six additional oblique/profile views

The six source crops were already available from the earlier GNM study and unused in the first HRNet stage; they are not fresh unseen source material. Keep only previously marked visible features, use the same pretrained model and fixed semantic map. The base crop is the sole accuracy output; fixed .9/1.1 bbox perturbations measure stability, rather than selecting the best output.

All six primary observation gates pass: 64 actual observed labels, weighted MAE 5.331px, 60/64 within 10px. A tentative raw-peak/stability/angle qualification accepts 48/64 proposals, with 44/48 correct within 10px and four high-confidence false accepts. It conservatively abstains on all sixteen labels beyond nominal 45° even though the base predictions for those observed points are all within 10px. Manju's nominal −80° nose has low raw score and 31.6px crop drift. Review occlusion, actual semantic correspondence and cross-view geometry before treating proposed points as fit constraints. Nominal source camera angles are approximate and labels are single-reader original observations.

![Actual oblique/profile comparison](actual-oblique-reliability.jpg)

## Reproduce

Use the existing lightweight GNM original-runtime directory as `ORIGINAL` (its frozen exact crop/config/result folders) and reproduce the [coordinate audit](../full-pipeline/README.md) in another external directory to obtain its full private `receipt.json` (the public aggregate omits raw point arrays). The original full audit SHA is locked in the frontal protocol. Fetch each relative source path in acquisition.json from the pinned official Git commit into `MODEL/upstream/`; verify its SHA-256; acquire only the exact weight from modelUrl into `MODEL/model.safetensors`. Place acquisition.json and protocol.json under MODEL and use the existing native PyTorch CPU environment (actual Torch 2.11.0+cpu, NumPy 2.5.2, OpenCV 4.11.0, safetensors 0.7.0, Pillow and two inference threads). Import the official landmark submodule directly using the listed source subset, without package-level automatic detector imports.

```sh
python run_anime_landmark.py --original "$ORIGINAL" --coordinate-audit "$COORDINATE_AUDIT_RECEIPT" --model-dir "$MODEL" --out "$FRESH_FRONT_OUTPUT"
# The oblique script expects the frozen frontal result as MODEL/out/receipt.json.
# Copy this study's immutable result.json there; keep the source protocol exact.
python oblique_reliability.py --original "$ORIGINAL" --model-dir "$MODEL" --out "$FRESH_OBLIQUE_OUTPUT"
```

The current notebook reads compact original [frontal result](result.json), [oblique result](oblique-result.json) and [owner readback](owner-audit.json). The original prospective [front protocol](protocol.json) and [oblique protocol](oblique-protocol.json) remain byte-exact. Fresh replay outputs stay external; the original private human-control image and output coordinate arrays are unnecessary for public distribution.
