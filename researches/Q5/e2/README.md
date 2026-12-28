# Q5/e2 — Opposite views must mirror: a model-free sheet check

**Status:** completed on eleven real AI sheets already in this repository (positive for repeated panels; one declared blind spot).

**Question.** Before any camera fit or 3D model exists, can a plain image test catch repeated or wrongly turned panels in an AI multi-view sheet?

**Idea.** Two orthographic silhouettes taken 180° apart are exact mirror images for any object. So each panel is compared with its nominal opposite twice: mirrored and unmirrored. If the *unmirrored* match is better, the two panels cannot be opposite views. The operator is [`base/qa/opposite_views.py`](../../../base/qa/opposite_views.py).

## Result

28 of the 33 AI-sheet pairs could be judged on the full outline or the crown part. Whole-outline verdicts:

| Sheet | 45/225 | 90/270 | 135/315 |
|---|---|---|---|
| Manju head | **conflict** | consistent | **conflict** |
| Lumine head | consistent | consistent | **conflict** |
| Willow bald | **conflict** | consistent | consistent |
| Willow bald v2 | **conflict** | consistent | consistent (*missed*) |
| Willow head with hair | abstain | consistent | consistent |
| Fischl hair | consistent | consistent | consistent |
| Pilot, Manju, Gemini A/B bodies | — | consistent | — |

- All five conflicts agree with anomalies already written by hand in the input notes (Manju 135/225 and 45/315 repeats, Lumine 315 repeating 45, both bald sheets' 225 panels). No pair without a known anomaly was flagged.
- Front/back pairs always abstain on the full outline, since those outlines are nearly symmetric. The crown part (cowlick) settles them when there is one: every judged 0/180 cowlick was drawn correctly mirrored.
- **Blind spot.** In *Willow bald v2* the 135 panel is a front-oblique, not a rear-oblique. Its outline still mirrors the 315 panel, so the check passes it. Look for facial features in panels labelled as rear views.
- The control silhouettes in [controls/](controls) come from a real 3D mesh and pass (mirrored IoU 0.95–0.96).

The 0.15 (part) and 0.05 (outline) margins and the solid-run crown rule were settled while looking at the first eight sheets. Both bald sheets and the Fischl sheet were added afterwards with everything fixed. This is a small sample, and perspective or a changed pose weakens the mirror identity.

## Worked case: which hip is the sword on?

Outlines cannot see a part drawn on the wrong side *inside* the body. A coarse 3D model can. In [full-body-four-view.png](../../../scratch/willow/inputs/views/body/full-body-four-view.png) the front and back panels put the sword on the wearer's left hip. The side panel faces image right, so it shows the wearer's **right** side, yet it draws the whole scabbard on top.

We built a 3D character from this sheet with the sword on the left hip and counted visible scabbard pixels: front 3,442; left side 1,590; **right side 154**; back 0. The side panel therefore contradicts the front panel. Both Gemini sheets are coherent by eye: full scabbard from the left, only the hilt or nothing from the right. Panel readings here are by eye, one part on three sheets; automatic part segmentation remains open.

**Practical rule:** decide the side from the front view, build it once in 3D, and ignore the panel that disagrees. Do not mirror the panel or move the part per view.

## Run

```bash
python researches/Q5/e2/run.py --output /tmp/q5-e2.json   # about 3 s, CPU
python base/qa/opposite_views.py SHEET.png --a 0.25,0,0.5,0.5 --b 0.25,0.5,0.5,1
```

Panel boxes are in [panels.json](panels.json), recorded output in [result.json](result.json). Compared with the [Q1/e4](../../Q1/e4/README.md) orbit audit, this needs only two panels and no calibration, but it reports a conflict without saying which of the two panels is wrong.
