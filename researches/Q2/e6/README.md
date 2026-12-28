# Q2/e6 — Reusable face topology and morph contracts

[Open the executed experiment notebook](experiment.ipynb) for research question, source attribution, actual geometry and expression diagnostics, measured results, and replay instructions. Three original external assets (Hinzka's two VRoid donors and SirRichard94's Godette) establish a same-family topology comparison and an independent lower-poly architectural contrast. The earlier [three-model HJT comparison](../../../references/hjt/README.md#shared-face-shell-architecture-across-three-actual-models) is complementary evidence.

## Replay

The notebook's default view inspects recorded aggregates and ordinary diagnostic images. For an authorized full source replay, acquire the three exact external files referenced in the notebook as `female.vrm`, `male.vrm` and `godette.blend` in a separate directory. The original environment was Blender 4.3.2, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, and DejaVu Sans. Run:

```sh
python replay.py /path/to/external/source-directory
```

The wrapper verifies original asset hashes, runs the four original analysis scripts in fresh temporary scratch, and compares both aggregate JSON files and both annotated images byte-for-byte. The four source outputs were independently replayed exactly in the original environment (the male morph-count caption was corrected from its hardcoded female count, with all measured aggregates unchanged). The code and rendered evidence are published; raw source VRM/BLEND files, source geometry, native morph arrays and the temporary native extraction remain external. Original source model licenses and the conflicting VRM embedded redistribution flag are documented in the notebook; credit: Hinzka/PerfectSyncSample (VRoid/pixiv); SirRichard94, Godette, CC BY 3.0.
