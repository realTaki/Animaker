# Q3/e8 — One big hair sheet or separate locks?

[Read the executed experiment notebook](experiment.ipynb).

**Status:** completed, **mixed**: separate locks look much better and cost no more, but their outline at new angles is 0.9 points worse, over the 0.5 allowed.

**Observed problem.** An animated Willow built by an agent drew her long hair as two large sheets, one inside and one outside, stretched over 26 guide chains, with a painted, cut-out fringe. It was quick to simulate and hid gaps, but a reviewer rejected it: the sheet had no depth between locks, no overlaps and no real tips. The [hair guide](../../../skills/design-to-3d/references/hair/layered-locks.md#hair-and-layered-strips) advises separate pieces.

**Question.** On the same head and the same reference, how much do separate locks gain, and what do they cost?

**Arms.** (1) the sheet; (2) separate locks started from [`hair-layout.mjs`](../../../base/neutral-study/hair-layout.mjs) and then adjusted by hand; (3) locks fitted to the drawing with the [e4](../e4/README.md) solver. The number of locks is an outcome, not a target: each arm adds pieces until the held views stop improving, and reports the count and triangles it used.

**Measures.** Outline error at fitted and untouched angles, number of visible lock tips and overlaps against the drawing, crossings between locks at rest and in a head turn ([crossing gate](../../../base/qa/triangle-crossings.md)), triangles, simulation time, and a blind preference between renders in the same material.

**Relation to [e7](../e7/experiment.ipynb).** e7 asks how well compact card representations reproduce existing game hair from known geometry. This experiment starts from a drawing and compares two ways of building. If e7 settles on a representation, arm 2 should use it.

## Result

![Drawing and every arm](comparison.png)

| Arm | Pieces | Triangles | Outline error: fitted / check / **untouched** | Tips, untouched (drawing 6.5) | Inner lines, untouched (drawing 13.8) | ms per frame |
|---|---|---|---|---|---|---|
| 1 sheet | 3 | 30,318 | 2.3 / 5.0 / **4.0** | 1.5 | 1.7 | 0.9 |
| 2a `hair-layout.mjs` as it comes | 33 | 10,560 | 8.3 / 8.6 / **10.3** | 5.0 | 6.4 | not timed |
| 2b separate locks, by hand | 48 | 26,880 | 3.2 / 4.4 / **4.9** | **6.5** | **18.0** | 0.5 |
| 3 solver of e4 | 4 | 1,226 | 3.3 / 4.6 / **7.0** | 3.0 | 1.6 | not timed |

Outline error is in percent of the crown-to-chin height.

| Rule | Asked | Found | |
|---|---|---|---|
| Blind preference | 6 of 8, painted 5 of 8 | 8 of 8, painted 6 of 8 | holds |
| Tips and inner lines nearer the drawing | both | both | holds |
| Outline at untouched angles | at most 0.5 worse than the sheet | 0.9 worse | **fails** |
| Cost | 4 ms, 30,000 triangles | 0.5 ms, 26,880 | holds |

- **What locks buy.** Real tips (as many as drawn, against 1.5 for the sheet) and lines between locks that hold from every side. The plain sheet lost all eight blind pairs.
- **Painted lines rescue the sheet partly.** With the drawing's strands painted on, it won two of eight pairs: the right profile, where its flow round the ear is nearer to the drawing, and the straight back view.
- **What locks cost.** Not speed: 48 locks with a chain each took 0.5 ms, less than the sheet's 0.9, because the sheet has more points to blend. The cost is hand work: 52 locks were traced, and 48 were still improving the check panels when the stopping rule ended.
- **Outline.** The sheet is wider and unbroken, so its border stays closer at new angles. The locks lose most at the lower tips and where they part.
- **Crossings.** Locks run through each other in 21,772 triangle pairs at rest (12,841 of them at the crown, where all roots meet) against 395 for the sheet. The worst sampled inter-lock total in the head turn is lower than rest (19,702); individual new and removed pair identities were not tracked. Hair and head cross in 236 pairs at rest and 288 at the worst moment, against 0 for the sheet: the timed simulation has no collision. They do not show in one flat colour, but would with transparency or cloth-like shading. Dot's [segmented groom](../../../tasks/willow/studies/segmented-groom/) has far fewer; ordering the locks in depth, as it does, is the next step.
- **Named defects.** From straight behind, the locks open a gap that shows the neck. On the right, two thin loops hang by the ear.
- **The two automatic starts are not enough.** `hair-layout.mjs` gives a plausible straight cut that has nothing to do with this drawing. The e4 solver, made for a closed face opening, finds the mass (4 pieces, 32 values) but no locks.

**Practical rule.** Build visible long hair from separate locks, and start from the drawing, not from the automatic layout. Lay them on one smooth outer shape read from four views, so that the outline is shared, and close the back with an inner sheet or liner down to the neck. This buys shape, not a finished groom: before release, order the locks in depth or cull hidden parts, check contact with the head through the actual motion, and close the gap at the neck. Keep one large sheet for hair that is seen small, from behind, or under other hair, and then paint the strands on it.

**Limits.** One character and one hairstyle, traced once by the agent that also judged the blind pairs; a person's choice is still missing. The 45° and 315° panels have a face at 20° but hair that looks nearer to 40°. The head has no shoulders, so hair in front of the body is only roughly placed. Tips and inner lines count, they do not say whether each tip is in the right place; the locks have about a third more inner line than the drawing.

**Correction after the first scored run.** Two errors had hurt the sheet: the hair mask of the drawing cut off the fringe tips, and the shell hung in front of the temple. Both were repaired, the crown was rounded for all arms, and a new shuffled set was judged and everything scored again. First run: blind 8 and 7 of 8; untouched outline 4.4 (sheet) and 5.0 (locks); tips 3.0 and 8.0 against 7.5 drawn. The verdict was "mixed" both times, on the same rule. The judge of the second set knew the first result.

## Run

```bash
python researches/Q3/e8/run.py                    # about two minutes on a CPU, four cores
```

Needs numpy, scipy, Pillow, opencv-python-headless and Node 22. All numbers: [result.json](result.json); traced locks: [locks.json](locks.json); blind choices: [judge.json](judge.json). A second run gave the same numbers except the timings, which moved by up to 0.07 ms. The shuffled pairs and their key are written to `dist/q3-e8`.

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
