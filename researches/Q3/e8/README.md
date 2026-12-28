# Q3/e8 — One big hair sheet or separate locks?

**Status:** in progress; protocol below fixed before the first scored run.

**Observed problem.** An animated Willow built by an agent drew her long hair as two large sheets, one inside and one outside, stretched over 26 guide chains, with a painted, cut-out fringe. It was quick to simulate and hid gaps, but a reviewer rejected it: the sheet had no depth between locks, no overlaps and no real tips. The [hair guide](../../../skills/design-to-3d/references/hair/layered-locks.md#hair-and-layered-strips) advises separate pieces.

**Question.** On the same head and the same reference, how much do separate locks gain, and what do they cost?

**Arms.** (1) the sheet; (2) separate locks started from [`hair-layout.mjs`](../../../base/neutral-study/hair-layout.mjs) and then adjusted by hand; (3) locks fitted to the drawing with the [e4](../e4/README.md) solver. The number of locks is an outcome, not a target: each arm adds pieces until the held views stop improving, and reports the count and triangles it used.

**Measures.** Outline error at fitted and untouched angles, number of visible lock tips and overlaps against the drawing, crossings between locks at rest and in a head turn ([crossing gate](../../../base/qa/triangle-crossings.md)), triangles, simulation time, and a blind preference between renders in the same material.

**Relation to [e7](../e7/experiment.ipynb).** e7 asks how well compact card representations reproduce existing game hair from known geometry. This experiment starts from a drawing and compares two ways of building. If e7 settles on a representation, arm 2 should use it.

## Details fixed before the first scored run

**Head.** Willow's bald head computed from her eight-view sheet by [Q7/e3](../../Q7/e3/run.py) at commit `5b8a898` (`from_sheet`), never changed here. It has no ears and no shoulders.

**Reference.** Her [head with hair, eight views](../../../tasks/willow/inputs/views/head-with-hair/generated-eight-view.png). One scale for all panels, read from eyes and chin.

| Panels | Use |
|---|---|
| 0°, 90°, 180°, 270° | fitted |
| "45°" and "315°" | check: they decide when an arm stops adding pieces. Eyes, mouth, chin and ear put them only about 20° from the front, so they are compared at 20° and 340° |
| 135° and 225° | untouched: scored once, at the end |

**Kept equal.** Head, reference, scalp liner under the hair, cowlick, material (one flat colour, two shade steps, ink where depth, piece or surface direction jumps), light, cameras, and the smooth outer shape that both arms are laid on. That shape is read from the four fitted outlines.

**Arms.**

1. *Sheet.* The construction of the rejected build, refitted: a puffy shell whose face opening is cut along the drawing, and two long sheets, inner and outer, over 26 guide chains, with its ripple. The hem is cut along the drawn tips too, which is the best case for a painted sheet.
2. *Separate locks.* (a) the untouched output of `hair-layout.mjs`, as the starting point; (b) after hand work: each lock is a pair of rails traced on one fitted panel and laid on the common shape, lofted by [`sweptRibbonData`](../../../base/neutral-study/swept-ribbon.mjs).
3. *Solver.* [e4](../e4/README.md) `arm3_compositional` on the four fitted masks. Its face opening has to be a closed hole, so the open neck is closed by a thin bar in the masks it reads.

**When an arm is full.** Locks are added one at a time, each time the one that covers most missing pixels on the fitted panels. The count is the first after which eight more locks improve the check panels by less than 0.1% of the head height.

**Measures.**

- *Outline error:* mean two-way distance between drawn and built hair borders, face opening included, in percent of the crown-to-chin height. Every arm may slide by up to 8 units to its best place in each panel. Where the drawing shows neck or clothes, hair is not scored.
- *Tips:* sharp outward corners of the hair border (under 75° across 12 units each way), found by the same code in drawing and render. *Inner lines:* length of ink inside the hair, per square root of hair area, drawing against render.
- *Crossings:* strict triangle crossings between pieces, at rest and at the worst of 16 moments of a head turn (60° each way, one second each way), and between hair and head.
- *Cost:* triangles, and milliseconds per frame for simulation plus moving the vertices, one thread in Node. The sheet rides its 26 chains; every lock has a chain of its own, and riding the 26 chains is timed as well.
- *Blind preference:* eight pairs, sheet against locks, at four still angles and four moments of the turn, order shuffled, same plain material; then eight more where the sheet also gets painted strand lines, which the original had. The judge is the AI agent that built the arms. It is told neither the order nor any number, but a sheet and separate locks can be told apart by eye, so this is a weak test and is reported as such.

**Separate locks win if** all of these hold; if only the first two hold the result is "mixed":

1. blind preference for locks in at least 6 of 8 plain pairs and 5 of 8 with the painted sheet;
2. on the untouched panels, tips and inner lines both nearer to the drawing than the sheet's;
3. outline error on the untouched panels at most 0.5 points above the sheet's;
4. at most 4 ms per frame, and at most 30,000 triangles.

Crossings are reported, not gated: the hair this copies also overlaps, and a crossing under an opaque lock does not show. A turn that adds more than a quarter to the crossings at rest, or that opens a visible hole, is named as a defect.
