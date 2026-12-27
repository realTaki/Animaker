# Q2/e1 — Whole visible hull and semantic chart baseline

**Status:** completed baseline (insufficient for clean editable head reconstruction on its own).

**Design.** Known-geometry Lumine benchmark (`10000007`), comparing 6 horizontal vs. 6 mixed-elevation training masks on 11 held views, plus `Face_Eye` front-chart fitting with oracle vs. RGB-tracked correspondences and visible seam controls.

**Evidence.** Mixed-elevation hull held IoU `0.9130` vs. `0.9068` horizontal; common visible depth MAE `10.44` vs. `11.22 mm`, with inaccurate concave eye regions and broken simplified topology. The `Face_Eye` oracle chart reached `1.290 mm` directed nearest mean at `66.71%` coverage, whereas sparse RGB tracking yielded `38.6%` coverage and `12.11 mm` error. Note that the HJT face mesh is an open front-facing layered shell, so evaluation uses visible surfaces rather than closed volume.

**References.** [HJT catalog](../../../references/hjt/README.md) · [Optical patch results](../../../references/hjt/optical-patch-experiments.md) · receipt `8ac9c27019535d6c41e26d583bed3bed41b38bcd71fc132509663b9eb0901516`.
