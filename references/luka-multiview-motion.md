# LUKA: diagnosing what breaks when a character turns or moves

[Creator’s case study (Japanese)](https://note.com/charm_lab/n/n754793a6514d), LUKA SOUND, 2026-12-29. One Blender character, not a controlled comparison of authoring tools. These are independent study notes, with no source assets or code. Numbers below are the creator’s measurements, not Animake acceptance thresholds.

### What the case distinguishes

- **Hair:** An outward tip disappeared when its edge met hair of the same value. The bun needed an intelligible path from the tie to the gathering point. A triangle on the back of the head, however, came from a sharp toon transition: broadening it preserved roughly 39% shadow coverage. These are three different fixes.
- **Face and clothing:** The creator widened the cheeks while moving the eye assemblies, rather than scaling the entire head. Lighting was selectively changed for the clothes. Skirt relief followed the advancing thigh, rather than expanding the whole skirt; the reported inside-point count went from 382 to zero in the tested pose.
- **Shoes:** After fitting rigid platforms, the old flexible-toe animation left a 43 mm gap at run toe-off and 34 mm when walking. Revising how the sole rolls brought reported planted-frame vertical errors below 0.001 mm. That number does not measure sliding or knee motion.

### How to try this in Animake (proposed, not validated)

1. **Classify a bad line before editing geometry.** At the failing angle compare a flat part-ID pass with the toon pass using the same camera and pose. A notch in the part silhouette points to geometry; an interior line that disappears with a flat material points to shading. For the latter, change only the ramp and separately compare transition width and total dark area. Hold a rear oblique view out for verification.
2. **Protect adjacent features.** For a cheek edit, record which landmarks move with the eyes and which must stay fixed (e.g. mouth center and chin). Recheck blink closure and profile. For a garment edit, isolate garment receivers; compare unchanged skin/hair pixels under the same exposure. Stress both a high knee and a raised arm. Count intersections as well as interior sampled vertices: neither count subsumes the other. Recheck the exported rig, not just its Blender drivers.
3. **Treat a shoe swap as a motion change.** Compare the existing gait with a rigid-sole variant under the same speed, stride timing, floor and camera. Draw the deformed heel and forefoot paths over a side view. Measure maximum world-space gap/penetration for the active support point only; during heel rise, support can roll toward the toe. Measure horizontal slip during stationary support, sole rigidity, knee reach and loop continuity separately. Record the worst frame; don’t penalize intentional swing clearance.

**Where this adds value:** [Q4/e7](../researches/Q4/e7/README.md) already tested contact-aware retargeting and found that contact-height improvement alone was insufficient. The new candidate is a *rigid shoe replacement* stress case, not a reclassification of that result. See the [appearance checks](../skills/design-to-3d/references/materials-render/appearance.md) and [stage checkpoints](../skills/design-to-3d/references/qa-export-tools/checkpoints.md).
