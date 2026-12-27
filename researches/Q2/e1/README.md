# Q2/e1 — Whole visible hull and semantic chart baseline

**Current experiment:** [Reader notebook with methods, actual inline figure, recorded results and replay entry](experiment.ipynb).

**Status:** completed baseline (insufficient for clean editable head reconstruction on its own).

![Actual source and candidate semantic chart overlays; cyan candidate, orange missed source](../actual-workflow/e1-actual-semantics.jpg)

**Design.** Known-geometry Lumine benchmark (`10000007`), comparing 6 horizontal vs. 6 mixed-elevation training masks on 11 held views, plus `Face_Eye` front-chart fitting with oracle vs. RGB-tracked correspondences and visible seam controls.

**Evidence.** Mixed-elevation hull held IoU `0.9130` vs. `0.9068` horizontal; common visible depth MAE `10.44` vs. `11.22 mm`, with inaccurate concave eye regions and broken simplified topology. The `Face_Eye` oracle chart reached `1.290 mm` directed nearest mean at `66.71%` coverage, whereas sparse RGB tracking yielded `38.6%` coverage and `12.11 mm` error. Note that the HJT face mesh is an open front-facing layered shell, so evaluation uses visible surfaces rather than closed volume.

**References.** [HJT catalog](../../../references/hjt/README.md) · [Optical patch results](../../../references/hjt/optical-patch-experiments.md) · receipt `8ac9c27019535d6c41e26d583bed3bed41b38bcd71fc132509663b9eb0901516`.

## Reproduce the actual study

[One shared original-driver entry](../actual-workflow/README.md) contains the path-portable actual scripts, exact source/input lineage, stage dependencies and run commands (e1-visible-hull through e1-interior). Run the check and init stages with the authorized external known-geometry dataset before these study stages. The archived actual experiment and dependency/receipt preflight are verified; the complete historical fit was not rerun solely for this archive. The displayed comparison is the original evaluated source/candidate screenshots with English labels.
