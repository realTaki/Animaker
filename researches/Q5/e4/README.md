# Q5/e4 — actual Willow temporal consistency diagnostic

[Open the executed experiment notebook](experiment.ipynb) for the complete reader-facing actual source images, code and results.

**Result:** preregistered primary gate failed. One observed abrupt discovery is
not an independent held positive, and the actual 3D camera or mesh is unknown.
The study detects *2D temporal inconsistency candidates*, never proves topology
birth/death or side migration.

## Source and reproduction
Use the user-supplied canonical silent input already in the project:
`scratch/willow/inputs/turntables/willow-gemini-turntable-silent.mp4`
SHA256 `e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b`.
The recorded visual stream was independently decoded with OpenCV 4.11.0:
720 frames, 1280x720, 24 fps, exact ordered BGR-frame-MD5 SHA256
`5c67da7b26aae1dc4dd0e704dd4002ff70ed15595224ebead536a5bfe55fd8d4`.
The 30 s video is one generated sequence containing distinct bald/head-with-hair/body
segments, not a calibrated camera track. No original audio or new duplicate video
is needed.

Dependencies: Python, numpy, scipy, OpenCV, Pillow. CPU-only 2 threads; actual
105-pair run took 20.73 s on Oracle ARM. Set `VIDEO` to the registered source
path and `STUDY` to an empty local work directory. Run the actual archived code
without changing configuration:

```bash
python inspect_video.py --video "$VIDEO" --out "$STUDY"
python temporal_annotation_inputs.py --video "$VIDEO" \
  --out "$STUDY/annotation-inputs"
python temporal_residual.py --video "$VIDEO" \
  --roster "$STUDY/annotation-inputs/raw-annotation-roster.json" \
  --out "$STUDY/frozen-scores"
python score_temporal_case.py --protocol temporal_case_protocol.md \
  --scores "$STUDY/frozen-scores/unlabelled-pair-scores.json" \
  --author primary-annotation-frozen.json --qa annotation-inputs/reviewer-qa62-frozen.json \
  --roster "$STUDY/annotation-inputs/raw-annotation-roster.json" \
  --out "$STUDY/result.json"
python present_temporal_case.py --study "$STUDY"
```

The stored original lock covers protocol, roster, author annotations and actual
score code. It predates algorithm scoring. Independent QA marked each of the
105 raw frame pairs blind to algorithm scores. Both reviewers agree on the
binary ordinary/J classification for all 105 pairs; exact S vs V subcategory
agreement is 89/105. Roster includes 50 ordinary calibration pairs (bald/hair),
17 discovery-window pairs (known observation), and 38 ordinary confirmation
pairs (body). No independent J in confirmation; do not calculate or claim
held sensitivity/AP. Timing fields and image-library versions may change full
rerun artifact SHA, but frame-byte provenance, pair roster, method and
reconciled decisions are fixed.

## Results
| Method | Calibrated threshold | Known f568->569 | Ordinary confirmation alerts |
|---|---:|---|---:|
| Raw local RGB | .1974418 | .1885110, missed, rank 11 | 0/38 |
| Flow-compensated | .0513287 | .1194260, alert, rank 1 | 7/38 |
| Flow + visibility gate | .0443703 | unknown (46.78% valid correspondence) | 8/38 |

All ordinary confirmation false alerts in flow variants occur during actual
sword-reveal transitions. Flow may reduce raw pixel motion but shifts the
calibration domain and can flag ordinary changing visibility. The 60%
reciprocal-coverage gate abstains at the real discovery, exactly where
correspondence breaks down. Abstention is **unknown**, not a green pass.
The known jump shows simultaneous hair shape, coat edge, a local cuff mark
and broad pose/framing change; the cuff mark lies near an occluding boundary,
so these images do not identify the physical cause. No algorithm was re-fit,
thresholds were not tuned after results, and the only evidence is one correlated
generated video.

Use `temporal-case-study.jpg` as the single canonical comparison figure.
Keep the video in its existing project location; extract raw frames and
diagnostic intermediate images locally only. The score result contains numeric
observational evidence, not game geometry, textures, fitted coordinates or
raw arrays.
