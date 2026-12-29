# Q9/e20 — Actual native garment hem: smooth surface vs explicit crease profile

[Open the single executed reader notebook](experiment.ipynb). Matched source-assisted visible material-grid marks on an actual CC0 Akane folded front hem, with two 20-vector representative bases, the same 120 triangles, one LS solve and shared camera/observation budget. No native P/depth/held observations provided to either fit. Both received identical two crease-row labels and 30/30 visible quantized 2D mark correspondences with calibrated triangulation. This is an oracle visible correspondence upper-bound local cloth study, not automatic image parsing, full-garment reconstruction, sleeve avoidance, or cloth simulation.

**Primary 3/4, reject as preregistered:** it requires both outputs physically valid, but A's smooth quartic profile creates 14 strict nonadjacent crossings; B's explicit two-crease family has zero and is individually valid. Unobserved 47-node RMS 10.619→4.698mm (−55.8%), held profile turn error71.133→6.204° (−91.3%); actual held silhouette95.512→95.621%; true whole surface RMS2.698→2.683mm, a small gain. Equal observed point RMS3.1855mm. Strong localized fold representation evidence on this one source and observation pattern despite failure of the full both-valid comparison. No post-score tuning.

The actual source geometry and texture are not distributed. Original Akane native geometry is CC0 ([upstream catalogue](https://booth.pm/ja/items/8861598)); only source-safe neutral renders, visible 2D labels/derived measurement receipt, actual outcome hashes and reproducible code are archived. The actual source grid is a native contiguous 60 original quads (not a synthetic surface). To reproduce independently, use Python 3.14.4, pinned requirements, Liberation Sans font and separately acquired original patch:
 
    python researches/Q9/e20/replay.py --repo . --akane-patch /path/to/Akane_1.1_patch.zip --out /path/to/new/hem-replay

The replay validates all frozen artifacts and actual outcome metrics except separately measured wall-time and verified linked hashes.
