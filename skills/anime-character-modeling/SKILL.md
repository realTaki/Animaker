---
name: anime-character-modeling
description: Build or revise a reusable, riggable 3D anime character from drawings or a turnaround. Use for multi-view fitting, facial edge flow, sculpting, hair and garment assembly, or diagnosing a model that looks right only from some angles.
---

# Model a character, not a screenshot

Deliver one editable, stationary model that survives a slow turn, posing, and export. A shader that makes it look drawn is a separate layer. Start at the earliest failing step below; do not rebuild a good body to fix a bad eye. For a reusable acquisition, modeling or review brief, select the relevant [prompt template](references/prompt-templates.md).

1. **Set the reference contract.** Prefer a controlled neutral 360° turn, with bare-head, bare-body and dressed views where available. Otherwise collect at least eight distinct orientations around the subject; include both profiles, both three-quarters and the back, plus close-ups where necessary. Keep private media outside Git. Record source revision, frame/time, observed features and uncertainties. Separate *observed*, *inferred* and *conflicting* details. A head-only image that crops the hair cannot establish its full length.
2. **Calibrate once.** Record handedness, forward/up axes, units, rest pose, camera type, scale, global roll and origin. Distinguish tilt from yaw. Track visible landmarks, occlusions and angular displacement; a video’s timestamp is not a turntable angle. Reject cuts and poor tracks. Select coverage across the turn rather than adjacent near-duplicates. Reserve entire angular intervals plus guard bands before sculpting. Freeze the same cameras for reference, baseline and candidate. A fitted camera shift is not a shape gain.
3. **Design the neutral topology before detail.** Annotate the physical openings and changes of direction on a low-density control cage. Block the naked head and body; use closed loops where skin must fold or surround an opening. Verify a coarse complete turn **without hair, clothing or view-dependent drawing**. The ring plan, eye/mouth tests and sculpt sequence are in [Topology and deformation](references/topology-and-deformation.md). A wireframe illustration is design intent, never a verified asset.
4. **Fit with controlled changes.** Record landmarks/outline bands in character coordinates. Change a named cage region or sculpt a localized residual on the actual surface, preserving adjacent forms. Refine only where the accepted cage cannot express the feature. Test against the real baseline under the locked camera, then open the withheld views. Evaluate both 3D shape and how the character reads at play size. Reject a camera or shader trick that wins the scalar metric but changes identity in the in-between view.
5. **Assemble and articulate.** Seat physical eye and lid geometry; bind expressions and verify paired eyes at rest, partial and full blink, with a fixed camera while the head bone turns. Match hair by roots, parting, locks, silhouette and negative spaces; it need not mirror the left side. Model clothes as separate volumes over the bare body; test hems, elbows, knees, fingertips and collars under a representative extreme pose. Add secondary hair/cloth motion only after static fit; do not correct a missing skull or exposed eyeball with a strand.
6. **Add the drawn appearance.** Compare neutral geometry, fixed ink and optional view-conditioned ink as separate passes. Inspect upper/lower lid ink, glints, nose/lip outlines, hair highlights and colored shadow in a slow orbit. Preserve a real exterior contour when suppressing a distracting interior line. Interpolate optional drawn corrections across unseen angles and test mirrored motion. Keep a portable, intelligible asset when custom drawing is disabled.
7. **Verify the artifact, not just the editor.** Export, hash the exact asset, re-import it through a separate standard loader, and rotate and pose it in both directions. Check skin weights, mouth opening, blink, collision and back-facing surfaces. Present actual paired plates **reference above / exported render below**; use a separately labelled overlay for silhouette, eye rims, ear and hair outlines. Include view/frame, approximate angle, release candidate and remaining visible mismatches. Report if material appearance or animation depends on a custom runtime.

## Reuse boundary and checks

Keep reusable topology, operators, materials and rig contracts in `base/`; put the measured parameters, private-source identifiers and styling choices for the calibration character in `reference/`, and use the same contracts for a new character in `scratch/`. Bind roles, rest axes, pivots, scale, physical and drawing coordinates explicitly. A second character must work without changing the core or copying the first character’s face dimensions. Record a new topology revision if connectivity changes; do not pass off a remesh as a shape-only edit.

Run `npm test` at the repository root. For a shape-only edit on a frozen skinned mesh, use the actual mesh name:
```sh
python base/qa/topology_gate.py old.glb new.glb --node "mesh name" --keep TEXCOORD_0 --keep JOINTS_0 --keep WEIGHTS_0
```
Omit an attribute only if it is not part of the frozen contract. This gate checks exported correspondence, not whether the authored network has useful edge flow or the result looks right.

