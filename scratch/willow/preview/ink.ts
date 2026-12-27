import * as T from 'three';
import {illustratedFill as fill,penPass} from '../../../base/drawing/illustration';
export {penPass};
export function illustratedFill(c:T.Color,name:string){
 const white=/Linen chemise|shorts|Shorts yoke|Scalloped neckline/.test(name),isSkin=/Shoulders|Bare leg|Hands|Explicit low polygon head|Auricle/.test(name);
 const hair=/crown|curtain|curl|lock|fringe|temple rim|cowlick/i.test(name);
 const low:readonly [number,number,number]=white?[.89,.87,.87]:isSkin?[.92,.85,.83]:/mantle|Mantle|Bishop sleeve|shoulder roll/i.test(name)?[.67,.70,.75]:hair?[.88,.82,.75]:[.78,.77,.79];
 return fill(c,low);
}
