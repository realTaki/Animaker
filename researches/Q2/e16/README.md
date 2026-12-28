# Q2/e16 — Eye and mouth openings in a computed head

**Status:** planned; starts from the head of [Q2/e15](../e15/experiment.ipynb).

**Question.** Can eye and mouth openings be cut into a head that was computed from pictures, at the place where the pictures show them, without damaging the shape around them? This also tests whether such a head is a useful start for a head with separate parts ([issue 6](https://github.com/realTaki/animake/issues/6), item 4).

**Arms.** Same head and same eye and mouth outlines read from the front picture.

1. Remove triangles whose centre lies inside the outline (jagged baseline).
2. Cut along the outline, with new points on the old triangles and a shared, ordered edge loop. This is the method of the [semantic face patch](../../../tasks/willow/studies/semantic-face-patch/README.md) and of [From block to moving apertures](../../../skills/design-to-3d/references/topology-and-deformation.md).
3. As 2, with edge loops of the head following the opening.

**Measures.** Opening edge against the drawn eye and mouth, in the front picture and on unused film frames, reported separately from the outline of the head. Movement of the surface around the opening, crossings, open edges other than the intended loops, triangle count. One test edit, such as making the eye larger, with the change outside the eye.

**Not in this entry.** Moving lids and lashes are [Q4/e2](../../Q4/e2/README.md). Teeth, tongue and the moving jaw are [Q4/e3](../../Q4/e3/README.md). This entry delivers clean ordered edge loops they can attach to, with a plain recess behind them so that the head can be looked at.

No result yet.
