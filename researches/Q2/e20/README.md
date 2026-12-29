# Q2/e20 — Identifying native facial functions before fitting their strengths

**Mixed: useful for scoped eye-function selection; whole-expression physical reject.** Begin with the [one executed experiment](experiment.ipynb). The original actual A/B [author report](author-README.md) and later [C follow-up](family-followup/README.md) preserve their different validation chronology.

Two original creator-authored Akane CC0 poses (F01_JITO and F02_smile) use an actual 4,077V/6,754T source with ten fixed native expression channels. Same known camera and independent actual target geometry for evaluation. A uses outer silhouette; B adds true visible local semantic pixels and source mouth pigment. C first qualifies the aperture, chooses a native eye-function family from source-observed endpoint renders, and fits strengths within that class. C bundles these changes, not an isolated factor ablation.

| Actual mean on the two original poses | A | B | C |
|---|---:|---:|---:|
| All ten coefficient MAE | .11842 | .18567 | .02504 |
| Active coefficient MAE | .46917 | .23792 | .06329 |
| Selected true vertex RMS (mm) | 3.989 | 2.161 | .803 |
| Five-view common-visible depth MAE (mm) | .5884 | .3643 | .03169 |
| Local feature IoU | .3573 | .5975 | .6933 |

A/B: five cameras were held until freeze, B 7/13 numeric gates (selected geometry/visibility improve, coefficients and contact gates fail). C: those five views are **historical regression**, not new held views. C 7/10 numeric gates, correct observed open/closed class; first case's source shape is actually worse than B (.801 vs .328 mm), and second case has 34 novel native skin pairs localized at the **mouth**, not the corrected eyelid. Independent fresh updated artist F03_wink is genuinely unilateral: predeclared class guard abstains before fit/held; three of four nonzero native keys fall outside the original ten. Neither whole-expression nor art/automatic-image inference is established.

Creator minto_akayama, [Akane CC0 original](https://booth.pm/ja/items/8861598). Actual CC0 rendered observations, original scalar results/boards, source templates and exact historical author manifests are included. Native FBX, source atlas/shaders, full truth/candidate geometry and private source archives remain external; see [source/replay scope](PORTABLE.md). All five full-resolution actual boards are linked in the single current reader. The original 11 cells and their outputs are preserved; only reader receipt/display cells were executed for the C appendix.
