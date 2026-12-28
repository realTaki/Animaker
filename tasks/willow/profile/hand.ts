import {Color} from "three";
import {CLOTH,tone} from "../../../base/drawing/paint-kinds";
import type {HandProfile} from "../../../base/model/hand";
import {EASE,FINGERS,GIRTH,jointsOf,openPose,restPose} from "../pose/fingers";
import {ARMS_DOWN} from "../pose/rig";
import {willow} from "./wardrobe";
/** Role-owned palm measurements and surface finish; no geometry solver here. */
const PALM = [
    [-0.066, 0.0226, 0.0216, 0, 0], [-0.045, 0.0214, 0.0194, 0, 0], [-0.025, 0.0204, 0.0170, 0, 0], [-0.008, 0.0200, 0.0154, 0, 0], [0.006, 0.0208, 0.0146, 0.0004, -0.0003],
    [0.022, 0.0236, 0.0138, 0.0008, -0.0006], [0.040, 0.0262, 0.0124, 0.0006, -0.0004], [0.054, 0.0272, 0.0104, 0.0004, 0], [0.065, 0.0262, 0.0080, 0.0005, 0], [0.073, 0.0236, 0.0052, 0.0008, 0], [0.077, 0.0200, 0.0027, 0.0010, 0],
];

export const CUFF=.060;
export const GLOVE=new Color(willow.palette.skin);
export const handProfile:HandProfile={
 palm:PALM,girth:GIRTH,fingers:FINGERS,
 joints:()=>jointsOf(openPose(1,EASE)),restPose,armsDown:ARMS_DOWN,
 cuff:CUFF,hemRadius:.0017,hemWidth:.005,color:GLOVE,
 sheet:(n,p)=>n.y>0.4&&p.x<.064?4:5,
 paint:(v,hem)=>{v.a=tone(CLOTH);if(hem){v.u=-1;v.v=-1;}}
};
