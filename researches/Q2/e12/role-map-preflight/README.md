# Q2/e12 — Practical role map reliability (actual nine views)

All eight actual original predicted normal/depth PNGs are canonical design inputs
under `tasks/{pilot,manju,willow}/inputs/views/head-bald/`; source provenance
`tasks/geometry-guidance-provenance.json` original project revision 71ef3e2231625b76001dd427e8bd2283b9e7f115.
The evaluated 9 exact external source crops (same original sizes and hashes in
that provenance) are role-specific RGB design observations, not 3D truth. The
actual known-model HJT depth anchoring study is a separate controlled evaluation
within e12; do not pool results or claim shape accuracy from these guide maps.
Manju's independently run authored native-face normal-relief E10 held profile
result is already measured: 2.058→2.760 px using two generated normal views,
3 new steep turns; it is neither a new E12 candidate nor 3D ground truth.

**Key observations**: all 9 pairs have sufficient gross registration after one
uniform 2D scale/translation fit to upper skull only, even though raw skull IoU
is as low as .563. Normal alignment scales .816–.963, depth .830–1.001. Upper
N/D IoU .962–.994 after fit, lower .905–.974. This is agreement in 2D only;
visible eye/chin/ear positions and actual depth still differ.

Median normal-predicted versus depth-derived gradient direction differences:
Pilot smooth 25.4/22.3/26.6°, ocular 58.3/75.4/112.1°; Manju smooth
14.9/18.5/32.6°, ocular 55.4/77.4/45.3°; Willow smooth 20.7/41.5/67.8°,
ocular 41.1/94.0/100.0°. Three eye regions are beyond 90° (on opposite sides
of orthogonal), and Willow profile is weak even in the broad smooth skin.
Raw unit norm within ±10%: Pilot 41–53%, Willow 64–67%, Manju 91–94%; the broad
±25% eligibility is 96–100%. These raw foreground tests include any visible
generated neck/garment; local gradient metrics restrict to actual source head
and separate observed optical boxes. Positive pooled scalar gauge per role
remains nonmetric; per-view gauges vary and smooth normalized residual
.78–.97, optical .94–1.68. All 6 eligible front/oblique nose-vs-cheek
ordering checks and 3 frontal centre-forehead-vs-side pass; profile nose
silhouette samples are not reliable interior points, correctly abstain.

Use predicted guides for coarse head depth ranking and normalized surface
orientation. First align to observed source skull without free warping;
preserve masks/semantic topology and evaluate each view. Confidence-weight
low-frequency skull/skin normals; suppress optical depth gradients and
uncertain profile evidence rather than copying them. Actual HJT E12 shows
unanchored relative depth can substantially worsen metric geometry even with
plausible RGB maps; keep true calibrated multi-view/semantic constraints and
independent checks on candidate geometry. No new mesh or estimated true metric
depth is claimed in this role preflight.

## Replay
Use the exact retained source crops (each SHA verified by the script).
```bash
python code/assess.py --repo /path/to/animake \
  --external /path/to/actual-external-crops.json --output /tmp/e12-role-map-replay
python code/summarize.py --result /tmp/e12-role-map-replay/result.json \
  --out /tmp/e12-role-map-replay/role-map-metrics.png
```
Role path schema in `code/external-source-example.json`; provenance gives
all frames, crop sizes/digests and original inputs. Pilot authorized source video
SHA4e2f21f6acc88930aeddd15087c9e84e1d57cdafe811f0010b77eac2f12e9fa6.
Run environment Python3.14.4 NumPy2.3.5 SciPy1.17.0 Pillow13.0.0; visual chart
uses Matplotlib. A fresh clean output execution of the complete preflight
reproduced aggregate and both visual files byte-for-byte:
result764d6c56b9b074da865e6587bc7973e342fd34bf4aa4d52f6f5f40c0e50206e6;
board0e8e8471e67246ab52ea0d831cb9b9df77ecdad17e4c89e1f2c4eab2095fbc12;
chart605efce0ecfbcbb46e0cd9c6763eacb6f68b9449a24a2923f9829a34223d2391.
No copied guide input, source footage or registered raw array in this package.
Embed the two actual figures plus aggregate reader table into the **one**
existing Q2/e12 experiment notebook.
