# Q1/e4 — Multi-view orbit auditing and camera calibration

**Current study: [experiment notebook](experiment.ipynb).** The notebook combines the question, protocol, actual executable AI-sheet experiment, held results, known-model aggregate, and limitations.

The frozen algorithm estimates orientation in a complete level orthographic orbit with adaptive masks, a 64-state cyclic hemisphere-flip model, exact horizontal-slice visual-hull raycasting, uncarved-axis containment, and a continuous-refinement veto. The registered nominal yaws are priors; they are not measured AI camera angles.

- [Camera solver](camera_audit.py) and [AI-sheet runner](run_ai_sheet_audit.py): the current runner writes a new receipt and recognizes both ineligible quarter-arcs and mask-audit abstentions.
- [Actual known-model results](actual-summary.json): three configurations from two HJT sources, 18 cases/144 views; 18 TP, one FP and no FN, mean yaw MAE 15.52° → 3.05°. Original known-geometry evaluation driver has not been recovered, so these are recorded results rather than a reproducible known-model run. Inputs and ownership are in the [HJT catalog](../../../references/hjt/README.md).
- [Original AI-sheet receipt](public-sheets-receipt.json): frozen actual decisions used to check replay; diagnostic-only figures from earlier revisions are available in Git history.
- [Confidence weighting](confidence-weighting/run.py) is a subsequent actual-source test in this same notebook. The [protocol](confidence-weighting/protocol.md), [external input schema](confidence-weighting/config.example.json), [candidate freeze](confidence-weighting/recorded-candidate-freeze.json) and [result](confidence-weighting/recorded-result.json) preserve a replayable controlled failure: graded face-shell mean IoU .60927 → .50137; Keqing tail weights saturate and exactly match uniform votes. Both complete gates fail. The author verified all 16 occupancy archives and scientific results exactly on a clean original CPU replay; the notebook shows aggregate inspection unless the authorized external inputs are supplied.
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
