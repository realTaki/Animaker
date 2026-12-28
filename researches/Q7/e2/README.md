# Q7/e2 — Head numbers: tuned by an agent or read off the outline by a program?

**Status:** completed pilot (one agent, one AI sheet, one known head).

**Question.** A head can be described by rows of three numbers: at each height, half width, front reach and back reach. Is it better to let an agent tune them against red overlays, or to let a small program read them from the drawings?

**Setup.** Both arms describe the same surface ([`section_rows.py`](../../../base/fit/section_rows.py)) and use only the front and side panels of the [bald Willow sheet](../../../scratch/willow/inputs/views/head-bald/inferred-neutral-eight-view-v2.png).

- **Agent:** guessed 18 rows from the picture, then corrected them twice from overlays. Its three rounds were frozen in [agent_rows.json](agent_rows.json) before the program was run on this sheet.
- **Program:** measures the outline at every pixel row and keeps the fewest rows that stay within a tolerance. A person or agent still has to give the height range of the ears, and of the nose for the last variant.

The 45° panel was used by neither arm. Error is the mean two-way outline distance in percent of figure height; ear rows are left out of the front view.

## Result

| Arm | Rows | Front | Side | 45° (unseen) |
|---|---:|---:|---:|---:|
| Agent, round 1 | 18 | 0.47 | 0.60 | 0.91 |
| Agent, round 3 | 23 | 0.37 | 0.44 | **0.85** |
| Program, 2 px tolerance | 21 | **0.17** | **0.15** | 1.03 |
| Program, 1 px tolerance | 38 | 0.15 | 0.13 | 1.04 |
| Program, 2 px, nose kept apart | 20 | 0.18 | 0.15 | 0.91 |

![Overlays of the agent rows and the program rows](overlay.png)

1. **On the drawings it was given, the program is two to three times closer.** It takes about 4 ms. The agent took three rounds and about 25 seconds.
2. **At the unseen angle the program is not better.** Two views say nothing about how square a section is or how wide the nose is, and extra rows do not help.
3. **Do not fold the nose into the head's front reach.** That pushes the whole cheek forward. Treating it as a narrow ridge cut the 45° error from 1.03 to 0.91. We added this after seeing the 45° overlay, so the known head below is the fairer test.

**Known head.** The same program was run on silhouettes of the repository's own Willow head cage, where every angle is exact. One 45° outline then sets the squareness `p`. The 23° and 68° outlines were not used.

| Section shape | 23° | 68° |
|---|---:|---:|
| Ellipse (`p` = 1) | 0.45 | 0.36 |
| Agent's habit (`p` = 0.82) | 0.55 | 0.54 |
| `p` fitted on the 45° outline (0.90) | 0.27 | 0.30 |
| Fitted, nose kept apart | **0.25** | **0.23** |

One oblique outline roughly halves the error, and the squareness the agent had been using by habit was worse than a plain ellipse.

**Practical rule.** Let the program read the numbers, keep the nose apart, use one trustworthy oblique view for the squareness, and spend the agent's attention on what outlines cannot show: ears, eyes, cheek planes and drawings that contradict each other.

**Limits.** The agent that tuned the rows also wrote the program. This is one run on one sheet, and token use was not recorded. Outline fit is not likeness. The sheet's own 45° panel is not calibrated, so part of its error belongs to the drawing. Rear angles of the symmetric known head repeat the front ones and are in [result.json](result.json) only for completeness.

## Run

```bash
python researches/Q7/e2/run.py --output /tmp/q7-e2.json --figure /tmp/q7-e2.png   # about 15 s, CPU
```
