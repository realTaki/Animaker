# Q9/e21 — Actual wrapped garment trim: explicit crease profile transfer and native seam

[Open the single executed reader notebook](experiment.ipynb). Fresh CC0 Akane native separate curved shoe-strap shell (distinct from the pending Q7/e9 main shoe and previous Q9/e20 hem). Actual selected three-side native wrapped quad strip 126 quads/252 triangles, 152 vertices; original omitted native side and end caps (48T) kept immutable as independent physical seam context.

**Formal 2/4 reject.** Both smooth and explicit crease patches are independently physically valid, with no strict self crossings. Equal observed visible grid labels60/60, same 36 vector coefficients, one LS and 252T. Explicit crease B reduces 92 unseen node RMS7.286→5.009mm and native boundary gap RMS4.057→2.222mm, but held mean silhouette falls67.614→64.977% (−2.64pp), native true RMS2.573→2.653mm worsens, crease-turn errors both2.167°. The angle metric is structurally non-discriminating in this observation pattern: both turns depend only on material-row levels already observed, and both different saturated v basis families agree at those fitted row levels even for interpolated u. Do not infer equal physical general crease behavior from that equality.

Seam diagnostic independently joins each candidate beside the unmodified 48T native omitted context without snapping or welding. Native closed full source had zero strict pairs; candidates have49 and54 seam-adjacent strict pairs, no nonseam pairs. Reduced boundary gap is not an assembly acceptance; B's seam-adjacent crossing count increases. No score-dependent tuning.

Initial source observation margin preflight rejected four oblique views (one foreground border pixel each) before any model fit or held view. The approved single prefit frame correction uses fixed 1.05× source bbox diagonal rather than 1.3× max extent; exact native source grid digest remains unchanged. All source physical cameras/resolution and both arms remain matched. The first rejection and corrected lock are recorded.

Original native source is CC0 ([upstream catalogue](https://booth.pm/ja/items/8861598)); no raw source mesh, candidate mesh, textures or native omitted context arrays distributed. Actual visible 2D markers and native neutral rendered images are source-safe. Independent replay uses Python3.14.4/pinned dependencies and separately obtained original patch:

    python researches/Q9/e21/replay.py --repo . --akane-patch /path/to/Akane_1.1_patch.zip --out /path/to/new/strap-replay

Reproduces exact actual source, observation, fit, held and seam diagnostics, permits only recorded actual fit times and verified linked digests to differ.
