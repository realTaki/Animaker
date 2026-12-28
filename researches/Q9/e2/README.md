# Q9/e2 — Corrective bend shapes on real character joints

**Status:** evidence ready. First actual native elbow trial frozen; author handoff and owner review pending.

**Second run.** An [independent run](second-run/README.md) on Willow's elbow (sleeve) and Pilot's knee (trousers) is complete: the claim holds there. At 90° the joint keeps 98 and 99% of its depth, against 72 and 71% with plain skinning; two more loops change nothing. The hollow behind the knee is not filled.

**Claim to test.** [`bendCorrection`](../../../base/rig/bend-correction.mjs) keeps a bent elbow or knee from thinning. So far this is measured only on a test tube (71% to 100% of joint depth at 90°).

**Inputs.** Willow's elbow and Pilot's knee from this repository (`npm run willow:export`, `npm run pilot:export`), with their own skin weights and clothes.

**Arms.** (1) plain skinning; (2) plain skinning with two more edge loops at the joint; (3) `bendCorrection`; (4) loops and correction together. Same mesh, weights, pose and camera otherwise.

**Measures.** At 0°, 45°, 90°, 120° and 135°: joint depth and cross-section area relative to rest, strict self crossings, largest movement away from the joint, and cloth clearance. Export to GLB as a morph target and measure the reloaded file.

**Fails if**, on either joint, arm 3 keeps less than 90% of the depth at 90°, adds self crossings over arm 1, or is no better than arm 2. If two extra loops do the same job, the skill should recommend those.
