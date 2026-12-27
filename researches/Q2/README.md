# Q2 — Recoverable, editable 3D head geometry from observations

**Question.** Which observed constraints, semantic surface representations and complexity levels recover actual head/facial-component geometry, and which degrees of freedom remain underdetermined by silhouettes?

**Hypotheses.** Region-specific independently editable surfaces may recover more physical information than over-dense silhouette hulls or a shared front sheet. Independently observed intermediate/occluded region evidence and visible semantic correspondence may improve depth without needing more triangles. Silhouette agreement does not establish concavities, rear domains, physical contact or anatomy.

**Metrics.** Actual exported topology/complexity, visible-region coverage and missing/excess pixels, held IoU and depth, true-visible surface distance/normal error, actual physical contact/intersections, one-control edit response and cost. Distinguish genuinely fresh held data, same-clip retrospective diagnostics, and oracle labels. Whole bare head and appearance require independent artistic gates.

- [e1](e1/README.md): hull and semantic-chart observability/complexity baseline — mixed, whole reconstruction rejected.
- [e2](e2/README.md): independent thin optical star and curved crease — scoped controlled positives.
- [e3](e3/README.md): iris outline, interior marker and multi-axis domain ablations — full component rejected.
- [e4](e4/README.md): original fixed-camera coefficient identifiability — private identifiability mechanism check; not main actual-model performance evidence.
