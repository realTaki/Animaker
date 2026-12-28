# Q3/e7 — One big hair sheet or separate locks?

**Status:** planned.

**Observed problem.** An animated Willow built by an agent drew her long hair as two large sheets, one inside and one outside, stretched over 26 guide chains, with a painted, cut-out fringe. It was quick to simulate and hid gaps, but a reviewer rejected it: good hair is usually built from some ten to twenty separate pieces, as the [hair guide](../../../skills/design-to-3d/references/topology-and-deformation.md#hair-and-layered-strips) now advises. The sheet had no depth between locks, no overlaps and no real tips.

**Question.** On the same head and the same reference, how much do separate locks gain, and what do they cost?

**Arms.** (1) the sheet; (2) about twenty locks placed by [`hair-layout.mjs`](../../../base/neutral-study/hair-layout.mjs) and then adjusted by hand; (3) the same number of locks fitted to the drawing with the [e4](../e4/README.md) solver.

**Measures.** Outline error at fitted and unseen angles, number of visible lock tips and overlaps against the drawing, crossings between locks at rest and in a head turn ([crossing gate](../../../base/qa/triangle-crossings.md)), triangles, simulation time, and a blind preference between renders in the same material.
