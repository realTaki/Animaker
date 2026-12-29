# Q10/e12 — Actual native skin tangent derivative with spatial weight gradients

**Scoped strong relative mechanism, absolute rejection: A2/5, B3/5.** Actual native separately authored CC0 [SiroinoSotai PC/Mobile](https://booth.pm/ja/items/8268676), two original source body variants, identical source P/I/J/W/rig/clip per arm. Existing actual native elbow/knee diagnostic rig clips, not captured motion or artistic source normals. Physical source truth = independently read actual posed **planar** triangle secants. Candidate prediction generated from original rest geometry/weights/rig joint matrices only, no actual posed native source vertex access until both prediction arrays sealed. No model/geometry/weights modified; no new asset, authored shading, Unity or renderer parity claim. Source files and raw arrays not distributed; actual source-native CC0 joint views/heatmap and scalar receipts/code are included.

For an actual oriented rest triangle `p(u,v)=p0+u*e1+v*e2` with affine original normalized weights `w_j(u,v)`, continuous LBS function `F(u,v)=Σ_j w_j(u,v)*(R_j*p(u,v)+t_j)`. Both arms evaluate one exact original source centroid and the same actual joint transforms at four held native diagnostic times. A assumes constant local weights, tangent `Σ_j w_cj R_j e_i`; its cross equivalent to proper orientation inverse-transpose actual blended rotation/linear matrix (independently verified4.86e−16). B includes actual source tangent weight gradient `Σ_j (dw_j)*(R_j*p_c+t_j)`. This analytic derivative predicts the *continuous* skin function, not the original planar rendered triangle interpolation of skinned endpoints. Native source true P read independently after prediction freeze (position matrix parity exact0). Do not claim the analytic derivative must equal the renderer's triangle secant. Both predictors keep exact original source P/I/J/W/skin/bind/geometry. No model/export change or fitted target coefficients.

Source original mixed source area: actual normalized moving-descendant weight variation threshold fixed, PC elbow181/knee384 and Mobile elbow55/knee83 triangles. Four held source case times .23/.61/.97/1.37s per four original case/variant combinations, 16 rows and all2,812 qualified real source observable facet occurrences; rest0 additional diagnostic not scored. Existing qualification's prior rough unnormalized count385 actual normalized384. Actual inherited original physical strict source context range0–10 (source PC knee .97, unchanged), global source degenerate0.

| Actual held source metric | A | B |
|---|---:|---:|
| Mean orientation-normal weighted RMS | 9.2936° | 3.8191° |
| Worst held orientation normal RMS | 24.7639° | 15.6841° |
| Worst held facet angular P95 | 58.8552° | 12.1062° |
| Mean relative tangent error RMS | .199333 | .045105 |
| Worst relative tangent RMS | .369161 | .095548 |
| Worst tangent direction P95 | 52.8365° | 12.5098° |
| Actual orientation reversals | 12 | 5 |
| Invalid predicted facets | 0 | 0 |
| Absolute predeclared gates | 2/5 | 3/5 |

B reduces mean normal angular RMS58.9%, relative tangent error77.4%, actual mean angular error lower at every held source case-time, max B−A is −1.063°. Four specific relative mechanism gates pass; absolute gate remains failed. Actual near-full PC elbow .97 source true planar facets highly compressed and dissimilar from derivative; worst B normal RMS15.684° fails10° and 5 residual actual orientation reversals fail0. Read-only actual source held `.97` witness: 4 B PC elbow reversed actual source triangles have true posed/rest area ratios2.8–7.7%, true secant condition12.99–36.21 and predicted analytic derivative condition16.84–39.99; error angle102.97–146.17°. Remaining B knee reversal true area ratio6.51%, actual true tangent condition14.87 and predicted39.68, error91.93°. Mobile original both joints no reversal. Red witness edges mark those actual source triangles where B predicts opposite orientation, not new physical source crossings. Normal field heatmap on actual original P/I is diagnostic orientation error rather than source art. Descriptive ordinary direct-linear rest normal mean RMS9.3598°; A's competent constant-local-weight inverse transpose baseline already tested. This is evidence why spatial weight gradients matter in varied native skinning and where continuous derivatives remain unreliable for sharply collapsed discrete facets, not candidate acceptance or general recommendation to replace native vertex normals. Source unchanged.

One current executed `experiment.ipynb` records original source gradient qualification, prospective gates, prediction freeze, actual held metrics and actual native comparison/witness images. `receipts/source-copy-receipt.json` documents original executed code and path-only portable source. CPU Python3.14.4/NumPy2.3.5/SciPy1.17.0/Pillow13.0.0. Actual source-only prediction .199 s, original native held evaluator1.617 s. These are local CPU measured durations, not whole modeling time. Optional authorized external source-only replay (new private outputs, exact original source hashes; no model edits):

```sh
python replay.py /authorized/external/siroino-native-source-directory /canonical/animake/checkout /new/private/scratch
```
