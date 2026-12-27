import { EASE, FINGERS, FLAT, openPose } from "./fingers";
import { buildCharacterRig } from "../../../base/rig/humanoid";
export { bonesOf,turnWorld, type Rig, type Chain } from "../../../base/rig/humanoid";

/** Rest place of each bone with the arms straight out, in metres (Y up, facing +Z, her left is +X). The right side mirrors the left. */
const PLACES: Record<string, number[]> = {
    pelvis: [0, 0.900, 0.014], spine_01: [0, 1.010, 0.022], spine_02: [0, 1.105, 0.024], spine_03: [0, 1.220, 0.010],
    neck_01: [0, 1.374, -0.024], Head: [0, 1.446, -0.006],
    clavicle_l: [0.016, 1.350, 0.010], upperarm_l: [0.128, 1.348, -0.038], lowerarm_l: [0.368, 1.348, -0.042], hand_l: [0.594, 1.348, -0.038],
    thigh_l: [0.085, 0.905, 0.024], calf_l: [0.076, 0.512, 0.012], foot_l: [0.063, 0.122, -0.030], ball_l: [0.063, 0.028, 0.080], ball_leaf_l: [0.063, 0.020, 0.146],
};
export const UPPER_ARM = 0.240;
export const FOREARM = 0.226;
export const THIGH = 0.393;
export const SHIN = 0.392;
/** How much larger her head and hair are than they are modelled. The bone carries it, so nothing else moves. */
export const HEAD = 1.12;
/** Degrees her arms hang below straight out while the mesh is bound, close to how she carries them, so that the shoulders bend little. */
export const ARMS_DOWN = 60;

/** Anatomical endpoints complete the finite skinned volume. */
const segmentEnds={Head:[0,1.69,-0.004],spine_03:[0,1.36,-0.020],pelvis:[0,1.000,0.020]};
export const {boundArms,reshape,kneeChains,buildRig}=buildCharacterRig({
  places:PLACES, fingers:FINGERS, flat:FLAT, ease:EASE, openPose,
  armsDown:ARMS_DOWN, kneeBack:-0.053, segmentEnds
});
