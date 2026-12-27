import {pinnedCageWeights} from '../../../base/model/cage-anchors';
import cage from '../profile/pilot-neutral-quads.json';
import cfg from '../profile/pilot-malar-rest.json';
// These are the author's complete lower cheeks, not the projected eye/ear masks.
// X in the local neutral cage only. Never edit wrist, rig, crown, ear or oral floor.
const smooth=(lo:number,hi:number,v:number)=>{const t=Math.min(1,Math.max(0,(v-lo)/(hi-lo)));return t*t*(3-2*t);};
const guard=pinnedCageWeights(cage.vertices.length,cage.faces,[...Object.values(cage.loops).flat(2),...cfg.neckAttachmentPins],cfg.semanticNeighborFalloff);
export const authoredMalar=(p:readonly number[],i:number):number[]=>{
 const [x,y,z]=p,ay=cfg.yBand;
 const w=guard[i]*smooth(cfg.absoluteXband[0],cfg.absoluteXband[1],Math.abs(x))*smooth(ay[0],ay[1],y)*(1-smooth(ay[2],ay[3],y))*smooth(cfg.zBand[0],cfg.zBand[1],z);
 return [x-Math.sign(x)*cfg.lateralNarrowMm*.001*w,y,z];
};
