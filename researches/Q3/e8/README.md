# Q3/e8 — One big hair sheet or separate locks?

**Status:** planned.

**Observed problem.** An animated Willow built by an agent drew her long hair as two large sheets, one inside and one outside, stretched over 26 guide chains, with a painted, cut-out fringe. It was quick to simulate and hid gaps, but a reviewer rejected it: the sheet had no depth between locks, no overlaps and no real tips. The [hair guide](../../../skills/design-to-3d/references/topology-and-deformation.md#hair-and-layered-strips) advises separate pieces.

**Question.** On the same head and the same reference, how much do separate locks gain, and what do they cost?

**Arms.** (1) the sheet; (2) separate locks started from [`hair-layout.mjs`](../../../base/neutral-study/hair-layout.mjs) and then adjusted by hand; (3) locks fitted to the drawing with the [e4](../e4/README.md) solver. The number of locks is an outcome, not a target: each arm adds pieces until the held views stop improving, and reports the count and triangles it used.

**Measures.** Outline error at fitted and untouched angles, number of visible lock tips and overlaps against the drawing, crossings between locks at rest and in a head turn ([crossing gate](../../../base/qa/triangle-crossings.md)), triangles, simulation time, and a blind preference between renders in the same material.

**Relation to [e7](../e7/experiment.ipynb).** e7 asks how well compact card representations reproduce existing game hair from known geometry. This experiment starts from a drawing and compares two ways of building. If e7 settles on a representation, arm 2 should use it.
