# Foot Study: toe articulation and pose-dependent folds

**Reference only.** Zack Z / @MENGYIZHANG10: [Blender update, 2027-01-02 UTC](https://x.com/MENGYIZHANG10/status/2139212079508939030) and [quoted Three.js study, 2026-12-24 UTC](https://x.com/MENGYIZHANG10/status/2136169060845191585). Two presentations of the same project, not evidence that both runtimes share a rig or shader.

## Evidence from the clips

- Sampled the 20-second Blender clip at 1-second intervals. From the sole side, toe spacing and flexion change; folds become more visible across the forefoot as the toes curl. Around 3–5 s the clip shows the skeleton, skin-weight colors and topology; around 9–12 s it pairs height, tangent-space normals, and unlit albedo with the lit surface. This separates visible changes in silhouette from apparent relief inside the silhouette.
- The earlier Three.js clip shows a mesh/toe rig, stocking stretch/skin weights and a dynamic wrinkle-map view next to the render. The author describes independently articulated toes. Neither post supplies the rig, blend functions, contact mechanics, performance data, or licensing for redistribution of assets. A labeled diagnostic is evidence of what was shown, not a replication of the simulation.

## What to try in Animake

[Max's gait study](maxt3chno-gait-setup.md) covers stance and foot planting; [LUKA](luka-multiview-motion.md) checks rigid-shoe contact. This source adds a **local close-up test**: a planted ankle can be stable while the toes move as a single block or the wrinkle texture stays frozen.

1. On an original mesh, expose **spread** at the toe bases and **curl** along each toe's local flexion chain. Test them separately before combining. Keep a skin-only, flat-lit version so a shading improvement cannot hide a broken joint or silhouette.
2. Compare rig-only against the identical motion with a local pose-driven crease normal/height response. Check whether folds appear in the compressing region and release toward the neutral pose rather than darkening the whole sole. If the character wears fitted hosiery, inspect it separately for visible skin intersections during combined curl/spread.
3. Lock the cameras/light/trajectory. Render neutral, spread-only, curl-only, combined and return-to-neutral from sole, oblique and profile views. Compare toe-tip gaps/trajectories, neighbor penetration and neutral-return residual; inspect rig/weights, flat silhouette and lit detail side by side. Check export and the destination viewer separately. At ordinary full-body shot size, use the detail layer only if the A/B difference remains visible.

Proposed tests only: no Animake experiment, character change, or default setting is claimed. No source media or assets are included.
