# Q1/e1 — Landmark reprojection vs. independent silhouette consistency

[Open the current executed notebook](experiment.ipynb) for the two actual-input studies, source comparison screenshots, recorded metrics, and replay entry. Both tests reject automatic camera corrections:

- **Pilot generated orbit:** 32 selected training and 10 previously interpreted held angles. Bounded smooth yaw lowers excluded-marker mean error from 3.595 to 3.193 px but raises independently held silhouette error from 3.358 to 4.370 px across every observable macro-region. Adding one shared tilted axis does not improve the held markers.
- **Lumine known-source open face shell / genuine generated sheet:** six true held upright angles yield 0.167° mean mask-only error; joint features measure five of six at 0.300°, failing complete coverage. Generated obliques and profiles disagree in contour/appearance; three rear panels are unsupported by the actual source shell. No generated pose correction accepted.

## Reproduction

The original seven actual drivers live in `code/`, and their original/portable hashes, protocols, frozen receipts and source-free measured aggregates in `receipts/`. No mesh is used to fit these camera studies. The two trials use different prepared external observation roots, rather than a synthetic substitute:

- Pilot: exact half-resolution 236-frame bald segment, full-resolution selected frames, existing pose and roster JSON/CSV, and independent source-region signals. Input motion originates in the [registered Gemini combined turntable](../../../tasks/pilot/inputs/manifest.json). Its exact prepared roster and actual frame hashes are listed in `receipts/external-input-identities.json`.
- Lumine: [HJT 10000007](https://hjtstudio.com/gi/10000007), exact privately prepared actual dense face-shell RGB/mask/semantic images with camera receipt and held known-view files, plus the repository's [genuine same-anchor generated sheet](../../../references/hjt/generated/face-shell-eight-view-ai.png). The full prepared input hashes are also listed in `receipts/external-input-identities.json`. Raw FBX, render banks and feature arrays remain external. The four ordinary screenshot comparisons in the notebook provide the visualization.

Install the existing `base/qa/requirements.txt` and optional `researches/requirements-notebook.txt`; the notebook defaults to recorded-aggregate inspection. From the repository root:

```sh
python researches/Q1/e1/run.py --study pilot --stored-results
python researches/Q1/e1/run.py --study lumine --stored-results
python researches/Q1/e1/run.py --study pilot --input-dir /private/exact-pilot-prepared --workdir /tmp/new-pilot-camera-study
python researches/Q1/e1/run.py --study lumine --input-dir /private/exact-lumine-prepared --workdir /tmp/new-lumine-camera-study
```

The driver verifies each exact prepared input, writes private output in a fresh external directory, and checks recorded scientific metrics at (10^{-7}) relative/absolute numerical tolerance. The path-portable driver was independently executed end to end on the original research cloud (x86_64, Python 3.12.16, NumPy 2.3.5, SciPy 1.17, OpenCV 4.11 and Pillow 13). All 407 prepared/generated input identities verified. Pilot four original observation/result receipts and two actual figures are byte-exact. Lumine entire known/AI numerical outputs and source library observations reproduced exactly; two visual boards are byte-exact, and the result JSON differs only at the new replay freeze digest. See [replay proof](receipts/clean-actual-replay.json). These are replays of the same historical split, not independent new source evidence. Original preregistration and freeze receipts are retained. The earlier library-only rejected feature extraction is documented in the original Lumine protocol and freeze hashes, not repeated as a current algorithm. The fresh replay freezes the finalized library before held evaluation.

[Shared calibration method](../../../skills/design-to-3d/references/inputs-camera/rigid-source-calibration.md) · [HJT catalog](../../../references/hjt/README.md).
