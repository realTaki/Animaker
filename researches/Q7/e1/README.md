# Q7/e1 — What contour overlays bought over nine agent revisions

**Status:** completed retrospective (one character, one agent, no control arm). It informs the planned three-arm Q7 comparison and does not replace it.

**Setting.** An AI agent built an animated Willow from [one AI four-view sheet](../../../scratch/willow/inputs/views/body/full-body-four-view.png) in nine archived revisions, with a non-expert reviewer commenting between them. Revisions 1–2 were judged side by side by eye. From r3 the head, and from r5 the whole body, was compared through red contour overlays at matched angles. From r7 the work moved to dance poses, hair and shots.

**Measurement.** Afterwards, all nine were rendered in one shared rest pose with an orthographic camera and scored against the sheet's outlines. Each revision gets one scale and each view one horizontal shift. Contour error is the two-way outline distance as a percentage of figure height, averaged over four views.

| Revision | Feedback used | Mean IoU | Median contour error |
|---|---|---:|---:|
| r1 | by eye | 0.777 | 1.48% |
| r2 | by eye | 0.778 | 1.39% |
| r3 | head overlay | **0.816** | 1.05% |
| r4 | head overlay | 0.809 | 1.04% |
| r5 | full-body overlay, measured proportions | 0.809 | **0.95%** |
| r6 | overlay plus animation close-ups | 0.805 | 0.99% |
| r7 | film comparison | 0.804 | 1.04% |
| r8 | film comparison (dance) | 0.786 | **1.35%** |
| r9 | film comparison plus overlay | 0.804 | 1.16% |

![Outline differences for r2, r3, r5, r8 and r9](outline-differences.png)

Gray is shared, red is sheet only, blue is model only.

## What we take from it

1. **A second look by eye barely moved the outline; the first overlay round did.** r1→r2 rebuilt the face, hands and clothes, but contour error only went from 1.48% to 1.39%. r2→r3 took it to 1.05%.
2. **Later work quietly undid the fit.** While the agent tuned dance and hair volume, r8 lost most of the gain. Extra outline area in the upper body doubled between r6 and r8 (11.0k to 23.2k px over four views). Overlay boards were still being produced, but nobody compared their numbers with the previous revision. Re-score the rest pose after *every* change, including animation-only ones.
3. **The score misses what the reviewer noticed.** After r5, the best contour score, the reviewer rejected a neck that broke when the head tilted and a profile mouth that looked like a pout. Neither shows in a rest-pose outline.

**Limits.** The sheet was also the modeling target, so this measures fit, not generalization. Revisions changed many things at once, so gains cannot be credited to overlays alone. The shared rest pose was written for the later skeletons and may cost r1–r4 some score. The oblique view is rendered at 36°, our estimate for that panel, and the sheet's own views are not calibrated.

## Run

```bash
python researches/Q7/e1/score_revisions.py --output /tmp/q7-e1.json --figure /tmp/q7-e1.png   # about 3 s, CPU
```

[masks/](masks) holds the rendered outlines and [result.json](result.json) the recorded scores. The character's source and renderer are not in this repository, so the masks can be re-scored here but not re-rendered.
