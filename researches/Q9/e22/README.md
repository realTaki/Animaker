# Q9/e22 — Actual V-neck flank: seam objective versus uniform point fitting

[Open the single executed reader notebook](experiment.ipynb). A real native CC0 Akane V-neck garment facet, disjoint from prior hem triangles. The reconstruction target is 36 true original quads/72 triangles and unchanged neighboring cloth is 24 native triangles. The native context figure identifies the exact target on the original actual garment (not reconstructed full costume).

Both arms receive the same source-assisted **visible-only** grid marks (25 patch marks, five external marks, all qualified), same 16 vector cubic tensor coefficients, same 72T and one LS. A uniform point fitting vs B weighted measured seam-position + finite external increment bundle. No exact C1 assumption or native position/depth to either fit.

**Formal primary 3/5 reject.** At two truly withheld seam columns, actual physical gap RMS .890→1.150mm and native turn error1.540→7.213° worsen. B fits the observed external increment better, but overflattens the real seam (native turns10.14–18.22°, B3.73–6.23°). Actual held attached mask98.675→96.822% within locked .02 noninferiority; both candidates independently physically valid and zero strict context crossings, same fixed original context. Whole patch true surface RMS .730→2.077mm, unseen node RMS1.003→2.617mm worsen. A ordinary observed point fit is preferred for this actual local garment; imposing smooth continuation at an intentional real bend is not necessarily beneficial. No claim about universal seam methods or dynamic cloth.

Original CC0 Akane native [source catalogue](https://booth.pm/ja/items/8861598), no raw source geometry or candidate arrays distributed. Source-safe actual neutral renders, visible 2D label/triangulation receipts, metrics and reader notebook. Independent replay first reconstructs Q9/e20 from exact original source, then reconstructs this source-only patch, verifies the original e20 face ordinals are disjoint before fitting, and repeats fixed scoring:

    python researches/Q9/e22/replay.py --repo . --akane-patch /path/to/Akane_1.1_patch.zip --e20-replay-run /path/to/e20-replay/run --out /path/to/new/collar-replay

Actual original source/observations/fit coefficients and visual outputs are validated by exact hashes; all metrics match except measured timings and verified linked receipt digests.
