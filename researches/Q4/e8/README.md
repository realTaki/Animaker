# Q4/e8: observing independent blink controls on native Pilot R212

**Scope:** controlled actual authored rig, not external-video skeleton or facial tracking. This experiment exercises a cached genuine GLR landmark model, a **custom** fixed-camera linear inverse GNM expression model, and the official 383→68 expression mapper. It compares raw and frontal-neutral-corrected mapper channels to a fixed RGB aperture baseline. The full official GMR image-to-coefficients model is not available in this environment. All preserved input/output receipts describe the real original Pilot R212 geometry and textures, not a synthetic primitive or substitute face. Source camera and head yaw, previous fitted 253-component identity, neutral eye geometry and frontal ROI calibration are known; held true masks and staged control labels enter evaluation only.

### Read

Open the one executed `experiment.ipynb` for the locked protocol, aggregate and actual visual comparison. `evaluation/result.json` has every sampled row and physical gate; `evaluation/uncertainty-diagnostic.json` describes frozen raw outputs separately from qualified observations. `evaluation/native-control-check.json` records the actual contralateral/Face protection and reversible staging. `evaluation/comparison-board.jpg` shows actual CPU-rendered source/candidates (not stock-renderer color parity). `readback/receipt.json` identifies genuine ordinary Three.js GLTFLoader geometry/weight readback, not full material evaluation. Source/fit/held/ordinary geometry images and binaries are hashed in receipts but not redundantly shipped here.

### Reproduce from exact local inputs

Use the original Pilot R212 role GLB SHA `5877e769d1076a9550120c40a9c3e479d13d406f0cda8a9ba478f32874e7073c`, not the distinct later canonical Q4/e2 fixture. Use the owner-retained previous corrected Pilot fit identity NPZ and prior Q2/e8 GNM working environment (upstream source, separately acquired official HEAD v4, GLR Edge XXS LiteRT and metadata, LiteRT dependency tree), official expression-mapper v4 TFLite + metadata, prior strict triangle gate and existing Three.js package. External asset/model hashes in `config.json` are mandatory, cached weights are not included here. Pinned GNM upstream `69a73d4e70c0daacdb2af9e71cc8e52260868781`; official mapper `90363294a9c1d3cefc2e983c6ab9e75ae34d178f`. Prior pinned source/license conditions apply; no proprietary model weights redistributed. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, LiteRT 2.5.0, C++ compiler, Node/Three.js, Pillow, two CPU inference threads.

```sh
python replay.py \
  --asset /path/to/original-R212.glb \
  --gnm-root /path/to/pinned-q2-e8-gnm-cache \
  --mapper-root /path/to/pinned-mapper-cache \
  --identity /path/to/prior-pilot-fit-geometry.npz \
  --strict-gate /path/to/strict_crossing_gate.py \
  --node-modules /path/to/existing/node_modules \
  --out /path/to/new-q4e8-run
```

The GNM directory has `upstream/`, `deps/`, and `weights/{glr_head_small.tflite,glr_metadata.json,gnm_head.npz}`. The mapper directory has `model.tflite` and `metadata.json`. Replay verifies hashes for source, model artifacts and strict gate, builds the existing CPU renderer locally, calibrates the three fixed frontal actual frames, captures the fixed roster, fits only from RGB observations, exports real clips and independently reloads ordinary geometry, evaluates actual physical contacts and replays the figure. It never overwrites the run or original source. Timing-bearing receipts can differ in a fresh run; scientific rows and identity/geometry contracts, not wall-clock time, are the comparisons.

`prereg.sha256` is the exact original pre-capture source lock. `postfit-export-shape-repair.diff` documents a one-line batch-shape adapter in only the final native GLB exporter after control predictions freeze. `post-eval-json-repair.diff` documents a final NumPy scalar JSON conversion after the first complete evaluation; `evaluation-first-error.log` and `first-evaluation-rendered.sha256` retain this failure and all first image identities. No refitting or change to thresholds, source input or candidate track. `final-source-lock.sha256` verifies the current executable source. The reader reverses both output-only code changes to verify the original prereg lock.

References: [GNM official source](https://github.com/google/gnm), [official OpenXR expression mapper](https://huggingface.co/google/gnm-expression-mapper-v4/tree/90363294a9c1d3cefc2e983c6ab9e75ae34d178f), [AnimeCeleb ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136680405.pdf) (context only, no dataset download).

## Independent actual measurement acceptance

The [independent read-only QA](independent-qa.json) verifies the exact 40-file source handoff, six cached model/prior artifacts and all 38 upstream acquisition files, original calibration-before-holdout and predictor-freeze chronology, and all 222 first/recovery actual PNG hashes. The original known-camera/native rig-controlled result remains **A 0/6, B 0/7, C 4/6, all rejected**.

For both GLR-derived approaches, all 146 observable slots across the actual 74 source frames are unqualified: median selected eye landmark uncertainty exceeds 24 px, including all 104 held slots. Thus held conditional MAE and answered neutral/wrong-side rates are undefined, rather than zero or successful. Raw unqualified mapper responses are a separate descriptive near-open diagnostic. The RGB aperture baseline C answers 104/104 held, MAE .19350464, 0/44 neutral false positives, 0/20 wrong-side responses, but misses six of eight actual blink peaks.

The genuine ordinary native readback verifies all 40 clips (29 original) across 296 sampled states and original source attributes; actual one-sided native actuation moves its own eye up to 16.658 mm with opposite eye and Face exactly unchanged. Native mechanism and observation confidence are separate from physical acceptance: relative to the matching true source state, summed new strict pair occurrences A/B 7,806 and C 5,910 across the declared eye/Face roster. Original overlaps also exist. Independent QA crosschecked all 1,320 retained positive witnesses and full contact sets at three selected states; it did not claim exhaustive recovery of every unpersisted pair identity. Actual renderer RGB and ordinary native geometry are distinct checks. This uses the authored Pilot R212 rig, exact controls and known camera/orientation/prior fitted identity; no genuine external-video tracking or full official GMR inference, human preference or final art claim.

The original frozen code and both output-only repair diffs, first failure log and recovered exact-222-image receipt remain unchanged. Source-only replay inputs have precise digest contracts in config.json; [verify_inputs.py](verify_inputs.py) accepts the same external input arguments as the replay except for the output folder, and checks the eight required source/weight/metadata/identity/gate digests, final locked source and original Three.js version without inference or rendering. The owner verified all eight original digest matches on the actual source computer before archival. Use the exact retained original local R212 export, not a later regenerated role guessed to be equivalent.
