import * as T from 'three';
import {illustratedFill as fill,penPass as pen} from '../../../base/drawing/illustration';
/** The film's dark warm brown ink and mostly flat paint, not Pilot's
 * purple-blue space lighting. The generic renderer is still entirely
 * independent of the role's particular geometry or reference image. */
export function illustratedFill(c:T.Color,name:string,pigment=false){
 const white=/Linen chemise|shorts|Shorts yoke|Scalloped neckline/.test(name),isSkin=/Shoulders|Bare leg|Hands|Explicit low polygon head|Auricle/.test(name);
 const hair=/crown|curtain|curl|lock|fringe|temple rim|cowlick/i.test(name);
 const cloth=/mantle|Mantle|Bishop sleeve|shoulder roll/i.test(name);
 const low:readonly [number,number,number]=white?[.82,.79,.78]:isSkin?[.90,.82,.77]:cloth?[.64,.66,.73]:hair?[.86,.78,.67]:[.72,.66,.63];
 const m=fill(c,low,[-.42,.78,.46]);m.vertexColors=pigment;return m;
}
function semanticInk(mesh:T.Mesh){
 const n=mesh.name.replaceAll('_',' ');
 // Fine ink is already geometry. Give its host the same ID to avoid making
 // eyelashes, iris gleams, stitch and painted hair grooves into black bands.
 if(/Explicit low polygon head|Shoulders and nape|Bare leg|Hands - articulated|Auricle|Inner ear|White of eye|Iris|Pupil|Lower eye light|Upper specular|Physical eyelid|Swept outer eyeliner|Upper lid fold|Outer lash|Warm eyebrow|Small smiling mouth|Mouth inner lip|Mouth pink cavity|Mouth upper tooth band|Tiny nose shade|Fixed mandibular ink/.test(n))return 'skin and facial drawing';
 // The source's continuous blonde mass should not advertise every
 // overlapping construction root as a closed ink island. Existing physical
 // ruled strand strokes and real depth discontinuities separate the ends.
 if(/crown|curtain|curl|lock|fringe|temple rim|cowlick/i.test(n))return 'hair';
 if(/Mantle|mantle|Bishop sleeve|shoulder roll/i.test(n))return 'outer coat';
 if(/boot|Boot|heel|Heel|sole|Sole|calf|Cuff/i.test(n))return 'boots';
 if(/Linen chemise|Scalloped neckline/.test(n))return 'Linen chemise';
 if(/Bodice|Corset/.test(n))return 'Corset';
 if(/Shorts|shorts/.test(n))return 'shorts';
 return n;
}
export function penPass(r:T.WebGLRenderer,scene:T.Scene,camera:T.Camera){
 return pen(r,scene,camera,{widthPx:1.40,strength:.98,ink:[.014,.010,.008],depthThreshold:.012,depthStrength:.70,groupStrength:.64,group:semanticInk});
}
