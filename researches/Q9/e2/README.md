# Q9/e2 — Corrective bend shapes on real character joints

**Status:** protocol fixed, not yet run.

**Claim to test.** [`bendCorrection`](../../../base/rig/bend-correction.mjs) keeps a bent elbow or knee from thinning. So far this is measured only on a test tube (71% to 100% of joint depth at 90°).

**Inputs.** Willow's elbow and Pilot's knee from this repository (`npm run willow:export`, `npm run pilot:export`), with their own skin weights and clothes.

**Arms.** (1) plain skinning; (2) plain skinning with two more edge loops at the joint; (3) `bendCorrection`; (4) loops and correction together. Same mesh, weights, pose and camera otherwise.

**Measures.** At 0°, 45°, 90°, 120° and 135°: joint depth and cross-section area relative to rest, strict self crossings, largest movement away from the joint, and cloth clearance. Export to GLB as a morph target and measure the reloaded file.

**Fails if**, on either joint, arm 3 keeps less than 90% of the depth at 90°, adds self crossings over arm 1, or is no better than arm 2. If two extra loops do the same job, the skill should recommend those.

## Details fixed before the first run

What the two files hold, and what follows from it:

- **Willow's elbow is a sleeve.** The model has no arm inside `Bishop sleeve l`, so the sleeve itself is the limb. "Cloth clearance" can only be checked against her other clothes (mantle, cuff, sleeve tucks).
- **Pilot's knee already has a cure.** Its trousers carry two helper bones, one that turns half as far as the shin and one that pushes the hollow of the knee out ([knees.ts](../../../tasks/pilot/motion/knees.ts)). Plain skinning in arms 1 to 4 gives the share of these helpers half to the thigh and half to the shin. The original helpers are added as a **reference arm (5)**, because they are what a modeler here would otherwise use. Clothes on the knee are its pads.

Definitions:

- Both joints bend from the pose the mesh is bound in, about the hinge at right angles to both bones. Child share `w` is the summed weight of the lower bone and everything below it.
- **Loops.** Every triangle is cut by two planes across the limb, a quarter of the limb radius above and below the joint. New points take the mixed weights of the edge they cut, which is what a loop cut does in modeling programs.
- **Depth.** The outline where the joint plane cuts the resting limb (trousers or sleeve only, without pads) is followed as the same material points into the bend. Depth is its greatest width seen along the hinge. The same number is taken on nine such cuts within one limb radius of the joint, and the thinnest is reported too.
- **Area.** Of the hull of that cut, seen across its own widest direction and the hinge.
- **Crossings.** Strict triangle crossings within three limb radii of the joint, on the same piece, and between it and its other clothes.
- **Away from the joint** means more than two limb radii.
- "No better than arm 2" means arm 3's depth at 90° does not exceed arm 2's.
- One target per angle is exported (45°, 90°, 120°, 135°). As an extra, 67.5° is measured with the 45° and 90° targets at one half each, as a driver would blend them.
