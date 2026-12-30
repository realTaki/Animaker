# Q4 — End-to-end character reconstruction on independent concepts

**Status:** active; first actual oral-motion geometry substage completed; separate facial-component comparisons active, integrated benchmark planned.

**Question.** Can the integrated head + layered-hair pipeline reconstruct convincing, physically clean, editable 3D models from AI-generated multiview sheets / turnaround videos on unseen concepts (`Pilot`, `Manju`, `Willow`) within practical CPU-first cost?

**Evaluation.** Combine whole-form visual review, signed contour/interior-feature overlays on held views, clay vs. stylized appearance comparisons, strict crossing and GLB reload checks, and end-to-end runtime/editability across the quality–complexity frontier.

See [inverse-modeling-research.md](../../skills/design-to-3d/references/research/inverse-modeling-research.md) and [tasks/](../../tasks/README.md).

- [e1](e1/experiment.ipynb): actual Pilot oral motion detects intermediate crossings missed at rest; shared-cavity morph gives zero sampled crossings, matched old delta reintroduces them. Whole-character stock motion review remains open.

- [e2](e2/experiment.ipynb): actual rooted lash-tuft and source-specific closed/smile arms (both rejected; real physical crossing and collapse remain).
- [e3](e3/experiment.ipynb): actual R194 modular mouth and jaw, C 5/8 and wider D 9/11 rejected; real oral/head crossings remain. Isolated known-source upper arch follow-up 4/8 reject: visible depth MAE improves, hidden whole-surface RMS worsens. Separate known-source native viseme inverse on three actual Akane creator endpoints: both exact, 10/10 absolute and6/6 comparative, restricted one-function search uses62 vs75 charged paired calls (not greater accuracy); native author contacts retained, not full speech.
- [e4](e4/experiment.ipynb): first personalized brow-only substage, held arc 15.87→8.69 px; both native animated arms fail clearance; bounded repair infeasible.
- [e5](e5/experiment.ipynb): actual 75% head triangle reduction; semantic 47/47 loops and improved native mouth motion, primary 6/8 rejected. Prospective protected-patch/exterior-QEM hybrid 4/4 goal, original C-vs-A 6/8; modern native import verified.
- [e6](e6/README.md): standardized moving showcase versus still review as a defect detector (planned).

## Shared actual Pilot facial-reference inputs

Three original single-call ImageGen sheets use the same registered neutral Pilot video crops: [eye-only](e2/inputs/eye-reference.png), [mouth-only](e3/inputs/mouth-reference.png) and [nine expressions](e4/inputs/expression-reference.png). The [exact shared prompts and output provenance](inputs/pilot-expression-provenance.json) retain all digests, labels and the generation conditions. The neutral anchors are video frame 240 (front) and frame 284 (estimated −39.61°), registered using the established [carrier cameras](../../tasks/pilot/studies/carrier-structure/protocol/cameras.json) and [spatial-cage replay](../../tasks/pilot/studies/spatial-cage/replay.py). These are actual new generated design targets; measure registration and non-target drift before interpreting their feature changes.

- [e7 — Actual motion contact and retarget quality](e7/experiment.ipynb): actual Pilot native walk onto Willow boots; floor gap 6.59→.525 mm, tangent drift .419→.062 mm and no new sampled crossings. Reach and cyclic velocity fail, 4/6 reject. A separate actual R212/current-Willow new pair C5/6 reject; independent 168 held times show floor6.585→1.202mm, tangent.412→.151mm, all9 native pair sets exact, phase derivative .2731m/s>.12. Stock culling diagnostic separate, not original replication. Group G3: other motion tasks remain open.

- [e8 — Native expression observation and control qualification](e8/experiment.ipynb): actual known-camera rig-planted Pilot R212, cached GLR with custom fixed-camera linear GNM expression inverse and official mapper, vs fixed RGB aperture. Both mapped controls abstain all104 held, RGB MAE .1935 with six of eight true peaks missed, actual new contact counts fail; all three registered methods reject. No external-video tracking or full GMR claim.

- [e9 — Actual cross-avatar native oral transfer](e9/experiment.ipynb): independent compatible creator VRoid Akari→Kimi with shared template lineage; A global affine, B local differential, same3 actual donor author keys and target truth frozen-held. Both4/6 reject, B3/5 relative, native endpoint RMS .0880→.1324mm, visible held oral IoU .9780→.9886 but novel strict occurrences804→853 and target outside study movement .1795mm. Source-restricted scalar/code/attribution only, no source/candidate render or raw.

- [e10 — Actual native animal-ear articulation](e10/experiment.ipynb): authentic CC0 Akane six authored ear-only static gestures, A6 free root Euler vs B2 fixed Y-only; both2/6, B1/4 relative, true native RMS7.284→12.826mm, novel host1887→2738. Near-Y controls only qualify scoped prior, not whole gesture or runtime PhysBone.
- [e11 — Actual native source morph control contract](e11/experiment.ipynb): actual CC0 Sick original ARKit vs creator custom unilateral morph sums to three independently authored VRC bilateral native shapes. Both0/3; gaze-only native standard A strong relative5/5, iris/appearance close; blink both same actual image hides −7.710mm original iris displacement and novel92 IDs. Native morph-only, no platform runtime parity.
- [e12 — Actual authored eye-bone and eyelid co-function](e12/experiment.ipynb): true CC0 Sick original eye rotations and indicated native lid field, same rigid optics B full-dose vs A bone-only. Actual Up opens/down covers aperture with B, source-relative novel eye/other18→26 and all18→66, both0/2, B5/7 relative. Actual source-input ablation, not fitted/runtime/held-target claim.
- [e13 — Blink and mouth on a head computed from a film](e13/experiment.ipynb): three shape keys on the five heads of Q2/e17. Lids that slide over the face, with squeezed triangles pushed apart, stay free of new crossings and folds in 20 steps on all five; straight lids fail on four. The painted lash and crease fray. All five heads were used to adjust the tool. [Guide](../../skills/design-to-3d/references/head-face/face-motion.md).
