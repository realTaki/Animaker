# Q2 — Recoverable, editable 3D head geometry from observations

**Question.** Which observed constraints, semantic surface representations, and complexity levels recover accurate, editable head and facial-component geometry, and which degrees of freedom remain underdetermined by silhouettes alone?

**Hypotheses.** Region-specific editable surfaces recover cleaner geometry than over-dense silhouette hulls or a single front sheet, while independent interior correspondences and oblique views supply depth that silhouettes cannot constrain.

**Metrics.** Exported topology/triangles, visible-region coverage, held IoU and depth MAE, 3D surface/normal error, strict crossings, one-control edit response, and runtime.

- [e1](e1/experiment.ipynb): visual hull and semantic-chart baseline (mixed; whole hull insufficient for clean head topology).
- [e2](e2/experiment.ipynb): independent thin EyeStar plane and curved eyelid crease (completed positive).
- [e3](e3/experiment.ipynb): iris-base outline, interior marker, and multi-axis domain ablations (negative for full rear coverage).
- [e4](e4/experiment.ipynb): actual Fischl eyepatch depth identifiability (mixed; oracle tracks improve front depth, extreme grazing remains ambiguous).
- [e5](e5/experiment.ipynb): actual Barbara RGB-only track qualification (negative: 5 tracks, 2 families; 6/3 required; no fit or held geometry).
- [e6](e6/experiment.ipynb): actual face-family topology and native morph contracts (two VRoid variants share all nine index buffers; Godette provides an independent low-poly contrast; three related HJT eye modules share a 98-triangle orbital transition band).
- [e7](e7/experiment.ipynb): actual fixed eye vs projected paint and viewer-driven yaw morph on Willow (3/5 reject). Held union error A/B/C 15.379/2.702/11.755 px; B retains ghosting, C plain GLB equals A and the driven closed blink introduces 63 strict pairs.
- [e8](e8/experiment.ipynb): actual GNM human-head prior (CPU mesh evaluation 6.6 ms; all absolute held gates fail even with broader coefficients; matched CPU/CUDA full fit worsens manual alignment; CUDA 2.38–2.54× faster; actual Pilot ROI correction 64.98→17.32 px, still realistic; HRNet anime landmark alternative passes 3+6 observed views; manual/HRNet shaped fits still visibly fail both human prior and native test).
- [e9](e9/experiment.ipynb): actual normal-to-depth integration (true split normals 5/5; one generated front 6/6; three generated views 10/10, held depth MAE 16.23→9.22 mm under exact camera/mask/semantic support; visible point estimates retain layer seams, not a complete mesh).
- [e10](e10/experiment.ipynb): smooth contour-defined base plus bounded local normal relief (actual HJT 4/5 and native Manju 3/5 primary gates; both rejected).
- [e11](e11/experiment.ipynb): actual HJT comparative ear gates fail; Manju oblique placement improves projected support/root but leaf geometry remains; generated normal relief fails 6/7.
- [e12](e12/experiment.ipynb): actual generated depth anchors fail 4/8; near-held normal-only 9.08 mm vs depth 30.48 mm and combined 29.68 mm. Nine actual role map pairs align coarsely but optical gradients conflict. Depth Anything V2 Small beats ImageGen depth 6/6 (30.76→8.38 mm on seven-arm near-held support); joint vs normal-only fails 3/5.
- [e14](e14/experiment.ipynb): real ears grown out of a computed head from three loops traced in one side picture. Closed with the head, about 3% of ear height from two known ears, painted copy removed. Most of the outline gain comes from any ear that stands out as the front picture says; a traced cheek line removes most of the 7% of extra width beside the ears. One command does it on any head GLB, also with neck and openings; 12 points per loop are enough, place and stand-out matter most. How to do it: [ear guide](../../skills/design-to-3d/references/head-face/ears.md).
- [e15](e15/experiment.ipynb): chin, jaw underside and neck of a computed head. Two joined forms remove all folds on five heads; the gain in accuracy is uneven.
- [e16](e16/experiment.ipynb): eye and mouth openings in a computed head. Clean cut along the drawn lines on three characters; separate eyes sit closer to unused film frames than painted ones on two of them, the mouth does not gain.
- [e17](e17/experiment.ipynb): the whole head from one film and one page of notes, on two heads the tools were not made on, and how exact each number read by eye must be. Most may be off by 2 to 5%; the head is as wide as the traced cheek line says. Of two agents with nothing but the guide, the first exposed faults in tool and guide, the second made a head without them.

For actual e1–e3, the [shared historical study workflow](actual-workflow/README.md) organizes the 24 original path-adapted scripts, dependencies, exact input/receipt identities, and three analytical figures. These entries share their real camera and fitting code.

The [actual Willow continuous-carrier role study](../../tasks/willow/studies/semantic-face-patch/README.md) adds an exploratory engineering result: local cuts preserve most parent facets and unchanged position/normal values through a shared physical assembly. A useful next controlled comparison is same-carrier extraction versus a separately fitted patch and transition collar, on a visually coherent shared face with matched feature controls. Compare retained geometry, the physical seam and neighboring normal bands, held contours, and local edit response.

[e13](e13/experiment.ipynb): actual semantic anatomical module head comparison. B structural strict pairs 0 vs A+620–704 in 18 states; original oral cap orientation corrected separately, all 13 closed oral solids consistently oriented across sampled poses. Source contour and art reject; separate from topology family observation and retopology.
