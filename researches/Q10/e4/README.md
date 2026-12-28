# Q10/e4 — Painting a computed head from several AI pictures

**Status:** planned. No result yet.

**Observed problem.** The heads of [Q7/e3](../../Q7/e3/experiment.ipynb) are painted by switching from the front picture to the side picture at about 52°. Eye corners appear twice, and the underside of the chin shows stretched line and neck shadow.

**Possible causes, not yet confirmed.** The eye sits in slightly different places in the two pictures, right where they meet. No level picture shows the underside of the chin.

**Arms.** (1) the current switch; (2) the join moved off the eyes, one picture owning each eye; (3) the side picture shifted to line up with the front picture before blending; (4) arm 3 plus plain skin colour wherever no picture sees the surface well.

**Measures.** On a known textured head rendered at the same angles: colour error against the true texture, doubled lash and iris edges, colour error under the chin. On Pilot, Manju and Willow: distance between the two copies of each eye corner, and renders at 30°, 45°, 60° and from below.

**Fails if** doubled edges remain on any of the three characters at 45°, or the front view gets worse than arm 1.
