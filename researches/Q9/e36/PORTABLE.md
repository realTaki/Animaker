## Local replay
- Acquire the exact credited original VRoid asset under its permitted terms; original is not distributed here. Source SHA-256 in protocol.
- Python NumPy/SciPy and existing Animake `base/qa/posed_glb.py` and its dependencies required. Set PYTHONPATH to that directory. Poses use source original binding. No network, model calls, learned model, or paid API.
- Run `python code/qualify.py SOURCE PRIVATE_OUTPUT`; retain code and geometry-only split hash. Then `python code/fit.py SOURCE PRIVATE_OUTPUT`; freeze private candidate hash and receipt before `python code/evaluate.py SOURCE PRIVATE_OUTPUT`. `python code/verify_aggregate.py PRIVATE_OUTPUT` checks recorded aggregate errors independently, not another fit. Keep all generated raw/private arrays in local restricted storage.
- `experiment.ipynb` reuses the archived aggregate result only and contains no raw assets or native derived imagery/coordinates. Full numbers from the frozen held audit; the chart is aggregate-only.
