import {buildHands as constructHands} from "../../../base/model/hand";
import type {Rig} from "../../../base/rig/humanoid";
import type {Sculpt} from "../../../base/model/sculpt";
import {handProfile} from "../profile/hand";
export {CUFF,GLOVE,handProfile} from "../profile/hand";
export function buildHands(rig:Rig,to:Sculpt){return constructHands(rig,to,handProfile);}
