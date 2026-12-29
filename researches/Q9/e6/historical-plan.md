# Q9/e6 — Body-to-garment morph transfer
**Status:** planned. No measured result yet.

**Question.** Can a bound body-to-garment deformation reduce local manual fit work for an actual editable role while retaining garment clearance, silhouette and UVs?

**Arms.** On the same real already-fitted body and garment, compare a competent independent per-shape garment adjustment with a fixed rest-space Surface Deform transfer (or an equivalent recorded cage/delta binding). Keep intended attachment seams and actual body shapes identical; isolate optional cloth simulation from primary morph transfer. Use actual original source pose and shape observations, matched edit budget and held combinations.

**Measures.** Rest/intermediate/full real morphs, protected bindings, clearance and strict crossings, collar/waist and hem drift, texture/UV retention, source contour, edit response and elapsed time. Verify final standard GLB weight/morph/pose readback. Compare [upstream garment morph implementation](https://github.com/EL4CTEO/blender-skills/blob/d26a1324ab74b5e1b952b1f7d5e776231d3aae8e/skills/blender-clothing/scripts/garment.py). Distinct from [e3](../e3/README.md), which tests constructing panels from two borders.
