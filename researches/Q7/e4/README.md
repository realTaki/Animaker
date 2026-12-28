# Q7/e4 — Horizontal bands on heads computed from outlines

**Status:** in progress. Fitting code runs; no result recorded yet.

**Observed problem.** The heads of [e3](../e3/experiment.ipynb) show horizontal bands in plain shading. A reviewer suggested that this is because all pictures are taken at eye level. Another possible cause is that every height is solved almost on its own.

**Arms.** On three closed heads with known shape: (1) the row method of [e2](../e2/experiment.ipynb); one continuous surface with (2) weak and (3) proper smoothing, each with level views only and with six views from above and below added.

**Inputs.** Exact outlines, and outlines with simulated drawing errors: wobble, small slides and angle errors of about 2°.

**Measures.** Strength of horizontal bands that are not on the true head, distance to the true surface without ears, and distance at nose tip and chin. The chosen setting is then applied to Pilot, Manju and Willow.

**Fails if** bands drop only at the cost of a larger shape error or a worn nose or chin.
