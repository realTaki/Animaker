# Q2/e8 — GNM human-head prior for stylized character reconstruction

[Read the executed experiment notebook](experiment.ipynb). The lightweight actual Dot Cloud CPU study tests official GNM Shape v4 and GLR Edge XXS on three real Animake source turns. The exact source model is a fast editable parametric human prior; it is not yet an accepted anime initializer in these conditions. The [bound/convergence sensitivity](sensitivity/README.md) retains the original gate failure even with wider parameters, while actual exterior crossing counts and visible distortions grow. The [official full pipeline CPU/CUDA trial](full-pipeline/README.md) completes all six fits, with 2.38–2.54× faster CUDA optimization but worsening manual source alignment in this registered-box condition. The representative Willow CPU rendering repair produces an actual misplaced fitted human head overlay; the independently diagnosed Pilot full-head ROI correction improves error 64.98→17.32 px, but the rendered realistic head remains unsuitable for anime geometry. The [anime-specific HRNet observation alternative](anime-landmarks/README.md) passes the same manual landmark checks for three frontal and six oblique/profile views; the tentative confidence/stability rule still has four false accepts. The official GPU-only LiteRT predictor probe could not initialize WebGPU in the provided T4 environment; the separate JAX CUDA fitting speedup remains measured. The [actual HRNet-target C96 substitution](landmark-to-gnm/README.md) uses the same neutral human GNM basis and two-view fit routine as manual targets: held scores are similar and both fail every absolute gate, while actual visual forms remain inadequate. The [actual native Manju front-shell comparison](native-manju/README.md) also fits manual and HRNet observations on an original anime-specific carrier, with zero measured strict rest crossings across all three actual arms. Feature error drops but local orbital geometry and visual anatomy regress; neither candidate passes art acceptance. The single notebook combines these distinct measured comparisons.

## Reproduce the actual CPU study

Download the pinned official source/model weights into a fresh working folder using `acquire.py`; `prepare_inputs.py` retrieves the exact authorized public source videos and the official human image, decodes the prespecified frames and writes the original inspection grid. `prepare_registered.py` regenerates every exact selected PNG using the frozen crop rectangles and config, checking the historical hashes. The original decoder/version and dependency record matter for exact crop replay. Supply the original Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, FFmpeg (see environment.json) and the small dependencies in `requirements-minimal.txt`. The full TensorFlow/JAX GNM package installation is unnecessary for this lightweight path.

From a fresh external working folder containing these source files:

```sh
python -m pip install --no-deps --target deps -r requirements-minimal.txt
python acquire.py
python prepare_inputs.py
python prepare_registered.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=deps:upstream python run.py
```

The original frozen source and input manifests are unchanged. The replay writes actual source and candidate arrays only under the local fresh work folder; the notebook reads the compact aggregate and ordinary comparison image. See [protocol](protocol.md), [input provenance](input-acquisition.json), [official source and weight digests](acquisition.json) and [full result](result.json). The full-pipeline comparison code is under [kaggle](kaggle/).

The original source-only manifest was independently verified at transfer (SHA-256 dfd6b0fb9c0428c274cf260e4b920da118d8882992e9e4c06a71f785f6957200). The notebook was independently executed from the real aggregate and exact ordinary comparison image.
