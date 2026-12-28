# Q2/e4 — Fixed-camera identifiability mechanisms

**Status:** active — real-data follow-up queued after the current head reconstruction work.

**Question.** When can calibrated silhouettes determine an editable depth surface, and when do visible interior correspondences or grazing-angle views supply the missing information?

**Next experiment.** Use actual known-geometry anime head components and a real editable candidate family. Hold camera and representation fixed while comparing silhouette-only observations, observed interior correspondences, and informative oblique/grazing views at a controlled budget. Measure held silhouette support, true surface/depth error, visible-region coverage, conditioning and geometric validity. Select the actual component and freeze its protocol after reviewing the current reconstruction evidence.

This general head-surface identifiability question complements rather than repeats [e3's iris-specific observations and domain test](../e3/experiment.ipynb). See [orthographic observability](../../../base/fit/orthographic-observability.md). The earlier synthetic mechanism check remains in Git history; no real-data result is recorded yet.
