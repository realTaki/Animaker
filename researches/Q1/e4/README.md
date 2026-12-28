# Q1/e4 — Multi-view orbit auditing and camera calibration

**Current study: [experiment notebook](experiment.ipynb).** The notebook combines the question, protocol, actual executable AI-sheet experiment, held results, known-model aggregate, and limitations.

The frozen algorithm estimates orientation in a complete level orthographic orbit with adaptive masks, a 64-state cyclic hemisphere-flip model, exact horizontal-slice visual-hull raycasting, uncarved-axis containment, and a continuous-refinement veto. The registered nominal yaws are priors; they are not measured AI camera angles.

- [Camera solver](camera_audit.py) and [AI-sheet runner](run_ai_sheet_audit.py): the current runner writes a new receipt and recognizes both ineligible quarter-arcs and mask-audit abstentions.
- [Actual known-model results](actual-summary.json): three configurations from two HJT sources, 18 cases/144 views; 18 TP, one FP and no FN, mean yaw MAE 15.52° → 3.05°. Original known-geometry evaluation driver has not been recovered, so these are recorded results rather than a reproducible known-model run. Inputs and ownership are in the [HJT catalog](../../../references/hjt/README.md).
- [Original AI-sheet receipt](public-sheets-receipt.json): frozen actual decisions used to check replay; diagnostic-only figures from earlier revisions are available in Git history.
- [Confidence weighting](confidence-weighting/run.py) is a subsequent actual-source test in this same notebook. The [protocol](confidence-weighting/protocol.md), [external input schema](confidence-weighting/config.example.json), [candidate freeze](confidence-weighting/recorded-candidate-freeze.json) and [result](confidence-weighting/recorded-result.json) preserve a replayable controlled failure: graded face-shell mean IoU .60927 → .50137; Keqing tail weights saturate and exactly match uniform votes. Both complete gates fail. The author verified all 16 occupancy archives and scientific results exactly on a clean original CPU replay; the notebook shows aggregate inspection unless the authorized external inputs are supplied.
- [Local antipodal-axis experiment](local-axis/run.py) tests a separate genuinely generated Fischl hair-only sheet against strict/global/local support. It improves mean held IoU .65713 → .75647 but fails the locked missed-foreground non-regression gate (5/6 pass). The [actual source comparison](local-axis/actual-held-comparison.jpg) shows the trade-off. The exact original solver, shared confidence core, freeze and [recorded result](local-axis/recorded-result.json) are available.
- [Boundary-band actual Barbara test](boundary-band/run.py) uses the same frameworks, four matched arms, and one fresh generated sheet. All six gates pass; hard-local still has higher held IoU, while the band recovers missing foreground with less excess than global. The actual [visual comparison](boundary-band/actual-held-comparison.jpg) and [recorded result](boundary-band/recorded-result.json) are embedded in the current notebook.
- The current downstream test is [Q3/e4](../../Q3/e4/experiment.ipynb); it finds no net held silhouette improvement.

## Reproduce

From the repository root with the optional notebook environment installed:

```bash
python -m pip install -r base/qa/requirements.txt -r researches/requirements-notebook.txt
jupyter execute --timeout=300 --output=experiment-replay researches/Q1/e4/experiment.ipynb
python -m unittest discover -s researches/Q1/e4 -p 'test_*.py'
```

For a machine-readable result without Jupyter:

```bash
python researches/Q1/e4/run_ai_sheet_audit.py --output /tmp/q1-e4-replay.json
```

The notebook uses actual repository AI images when present; a sparse checkout shows the recorded receipt explicitly if the input images are missing. Replay files are local and should remain untracked. Status/decisions were independently reproduced on ARM; small floating-point score differences across hosts can occur. Prior detailed iteration and figure: canonical predecessor `b8fa8faef7ec33bb758d3103e904ca9e59d45cd3`.

For the known-source confidence study, supply the external config and run the three frozen stages without overwriting recorded results:

```bash
cd researches/Q1/e4/confidence-weighting
python run.py fit --config /path/to/private-config.json --output-dir /tmp/confidence-replay
python run.py freeze --config /path/to/private-config.json --output-dir /tmp/confidence-replay
python run.py evaluate --config /path/to/private-config.json --output-dir /tmp/confidence-replay
python verify_replay.py /tmp/confidence-replay
```

The original frozen preregistration identifies its historical source bytes; the current manifest checks the path-portable source files and exact recorded numerical artifacts. Original handoff archive SHA256 04b74775468dd1e083ad1fb72bf752fefdb13076f0460c7e8e71f047cbe2b0fa; its redundant summary and figure have been consolidated into the notebook.

### Local-axis actual replay

Generated fitting needs only the exact repository [Fischl input](../../../references/hjt/generated/fischl-hair-eight-view-ai.png). Held evaluation requires the external authorized source directory identified by [source-preflight.json](local-axis/source-preflight.json), containing the exact private geometry and component receipt. The notebook executes fitting and candidate freeze if the image is present, and executes the actual held evaluation only with ANIMAKER_FISCHL_SOURCE_DIR set. CLI equivalents:

```bash
python researches/Q1/e4/local-axis/run.py fit --image references/hjt/generated/fischl-hair-eight-view-ai.png --output-dir /tmp/local-axis-replay
python researches/Q1/e4/local-axis/run.py freeze --output-dir /tmp/local-axis-replay
python researches/Q1/e4/local-axis/run.py evaluate --source-dir /private/authorized/fischl --output-dir /tmp/local-axis-replay
python researches/Q1/e4/local-axis/verify_replay.py /tmp/local-axis-replay
```

Exact preregistration [protocol](local-axis/protocol.md) and [generation receipt](local-axis/generation-receipt.json) record the original input and fixed experiment. The original author path-portable actual fit on PHX reproduced all three compressed candidate archives and training numbers (fit receipt 38227f34…, freeze 99b8492c…). Independent portable held replay on the authorized cloud source reproduced every per-view metric, gate and candidate hash (held receipt SHA-256 11975cfd2b0ba998686c4a9dd610cdb906c97742b53d8df9920f04b944ae0714). The notebook's new generated-only fit independently matches all three candidate bytes. Original source package SHA-256 28bd9892057dc97b7b5746e7d79c6999fc79ed986c7fcd936a56f0be1a8f6e4d; standalone summary consolidated into the current entry, source and receipts unchanged.

### Boundary-band actual replay

The exact genuine [Barbara input](../../../references/hjt/generated/barbara-hair-eight-view-ai.png) suffices for fitting and freezing four support variants. The eight true held rasters represent four distinct mirrored antipodal axes, not eight independent subjects. The full held replay uses source directory identified by [source-preflight.json](boundary-band/source-preflight.json).

```bash
python researches/Q1/e4/boundary-band/run.py fit --image references/hjt/generated/barbara-hair-eight-view-ai.png --output-dir /tmp/boundary-replay
python researches/Q1/e4/boundary-band/run.py freeze --output-dir /tmp/boundary-replay
python researches/Q1/e4/boundary-band/run.py evaluate --source-dir /private/authorized/barbara --output-dir /tmp/boundary-replay
python researches/Q1/e4/boundary-band/verify_replay.py /tmp/boundary-replay
```

Optional [source importer](boundary-band/inspect_source.py) uses ANIMAKER_BARBARA_FBX and ANIMAKER_BARBARA_PREPARE_DIR, separately acquired external FBX, and Blender 4.3.2. The actual source prep files were reproduced byte-exact by the author. The path-portable PHX fit reproduces all four compressed candidate archives and training numbers; prior held metrics independently replayed exactly. [Proof](boundary-band/replay-proof.json), [protocol](boundary-band/protocol.md), [generation receipt](boundary-band/generation-receipt.json). Original handoff archive 23e0b02cfecd81d412db6d7c0c53576044b7f2cfcea1e0331d5fb3cfa237ec4e, manifest dbe00d935711105c297f25d2c21a9aa371ed365f1b1d72c24ad41740d4dd2881. Its separate narrative is consolidated in the one notebook and this replay guide.
