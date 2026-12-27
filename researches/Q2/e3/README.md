# Q2/e3 — Iris-base identifiability: outline, interior markers, and multi-axis domain

**Current experiment:** [Reader notebook with methods, actual inline figure, recorded results and replay entry](experiment.ipynb).

**Status:** completed negative (depth and crossings improved, but full rear-surface coverage remained incomplete).

![Actual iris outline, marker and depth-error comparisons across held views](../actual-workflow/e3-actual-iris-observability.jpg)

**Design.** Matched front-domain plane/ellipsoid-cap ablations on Lumine's two `60 T` iris-base parts: (1) silhouette outline only, (2) adding visible 2D interior marker correspondences, and (3) comparing front-domain (`<=90°`) vs. beyond-tangent polar charts (`97 V / 168 T`) across 7 training masks (including pitch/rear) and 10 held camera pairs.

**Evidence.**
- Outline-only shallow cap failed geometry/contact (`depth MAE 2.5152 mm`, `25/27` host crossings).
- Interior markers cut isolated depth MAE `2.5152 -> 0.7564 mm` and host crossings `25/27 -> 0/0`, but overlapped `0/413` held rear source pixels.
- Multi-axis beyond-tangent model B improved weighted rear recall `74.56% -> 89.25%` (`+14.69 pp`, below the `+20 pp` target) with `0` strict crossings and nearest-error ratio `0.922`, showing that coarse radial sampling still missed steep rear-facing facets.

**References.** [Iris negative](../../../references/hjt/iris-negative-experiment.md) · [Marker follow-up](../../../references/hjt/iris-observability-followup.md) · [Multi-axis note](../../../references/hjt/iris-multiaxis-identifiability-note.md) · [Observability guide](../../../base/fit/orthographic-observability.md).

## Reproduce the actual study

[One shared original-driver entry](../actual-workflow/README.md) contains the path-portable actual scripts, exact source/input lineage, stage dependencies and run commands (e3-iris-outline through e3-multiaxis-held). Run the check and init stages with the authorized external known-geometry dataset before these study stages. The archived actual experiment and dependency/receipt preflight are verified; the complete historical fit was not rerun solely for this archive. The displayed comparison is the original evaluated source/candidate screenshots with English labels.
