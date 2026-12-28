# Q2/e6 — Reusable face topology and morph contracts

[Open the executed experiment notebook](experiment.ipynb) for research question, source attribution, actual geometry and expression diagnostics, measured results, and replay instructions. Three original external assets (Hinzka's two VRoid donors and SirRichard94's Godette) establish a same-family topology comparison and an independent lower-poly architectural contrast. The earlier [three-model HJT comparison](../../../references/hjt/README.md#shared-face-shell-architecture-across-three-actual-models) is complementary evidence.

## Replay

The notebook's default view inspects recorded aggregates and ordinary diagnostic images. For an authorized full source replay, acquire the three exact external files referenced in the notebook as `female.vrm`, `male.vrm` and `godette.blend` in a separate directory. The original environment was Blender 4.3.2, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, and DejaVu Sans. Run:

```sh
python replay.py /path/to/external/source-directory
```

The wrapper verifies original asset hashes, runs the four original analysis scripts in fresh temporary scratch, and compares both aggregate JSON files and both annotated images byte-for-byte. The four source outputs were independently replayed exactly in the original environment (the male morph-count caption was corrected from its hardcoded female count, with all measured aggregates unchanged). The code and rendered evidence are published; raw source VRM/BLEND files, source geometry, native morph arrays and the temporary native extraction remain external. Original source model licenses and the conflicting VRM embedded redistribution flag are documented in the notebook; credit: Hinzka/PerfectSyncSample (VRoid/pixiv); SirRichard94, Godette, CC BY 3.0.

## Complementary HJT source-family interface analysis

Three related actual Girl-family assets (Lumine, Barbara and Ayaka) reveal an additional interface detail: each has the same largest welded Face component, 572V/1,042T, and a different broad binocular Face_Eye module (main 726/645/706 welded vertices). Each pair of module surfaces shares 98 geometrically coincident triangles, 196 mapped edges, and an annular overlap strip. The Face48 and Eye50 boundary loops have zero direct corresponding positions within 0.01mm, yet all of those boundary points coincide with positions on the opposite component. Interpret the overlap as source authoring/export architecture, not a claim of physical assembly or global family coverage. The useful original modeling pattern is to author a broad common physical collar once and let the interior eye module vary over a stable semantic interface.

The [source-free aggregate](hjt-template-family-aggregate.json) is produced by [hjt-template-family.py](hjt-template-family.py) from the three exact externally authorized private source-inspection JSON arrays:

```sh
python hjt-template-family.py --lumine "$LUMINE_INSPECTION" --barbara "$BARBARA_INSPECTION" --ayaka "$AYAKA_INSPECTION"
```

Original source-only run and immutable input SHA identities verified; no game mesh, image texture, vertex/index arrays or model transfer in this public repository. The earlier existing reference board illustrates the same broad eye-module concept across Lumine, Fischl and Keqing; this separate new Lumine/Barbara/Ayaka measurement establishes the interface overlap counts. Source attribution: [HJT source catalog](https://hjtstudio.com/sources).
