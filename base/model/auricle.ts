/** Independent ear surface and the short rooted hair below a long hairstyle.
 * Inputs use the author's Y-up, +Z-forward coordinates; dimensions in metres. */
import {Vector3} from 'three';
import {grid} from './form';
export type EarForm={center:number[],width:number,height:number,depth:number,lean:number,flare:number,tilt:number,lobeTaper:number,lobeRake:number,tragus:number,helix:number,innerCup:number};
export function earField(e:EarForm,ax:number,y:number,z:number){
 const up=y-e.center[1],dz=z-e.center[2],h=e.height-e.depth,t=Math.max(-1,Math.min(1,up/e.height)),lobe=Math.max(0,-t),w=e.width*(1+.11*t-e.lobeTaper*lobe*lobe)-e.depth;
 const notch=e.tragus*Math.exp(-((t+.06)**2)/.052),shift=e.lobeRake*lobe*lobe-(dz>0?notch:0.);
 const a=(dz+e.lean*up-shift)/w,b=up/h,l=Math.hypot(a,b),rim=l<.01?-w:l*(l-1)/Math.hypot(a/w,b/h);
 const ridge=e.helix*Math.exp(-((l-.80)**2)/.038)*(1-.50*lobe);
 const bowl=e.innerCup*Math.exp(-((a+.1)**2+(b-.04)**2)/.22);
 return Math.hypot(Math.max(0,rim),(ax-e.center[0]+e.flare*dz-e.tilt*up-ridge+bowl)/1.14)-e.depth;
}
/** A continuous closed short-hair surface behind the ear. Actual pinna protrudes
 * from it; front/back curtain strands remain genuine occluders. Never a decal. */
export function temporalUndercoat(e:EarForm,side:number,style:{inset:number,span:number[],lean:number,centerShift?:number[],lobeRecess?:number,templeJoin?:{advance:number;rise:number;fade:number}}){
 const [x,y,z]=e.center, [thickness,hs,ws]=style.span;
 return grid(42,34,(u,v)=>{
  const lat=(v-.5)*Math.PI,az=(side>0?u:-u)*2*Math.PI;
  const dy=Math.sin(lat)*hs,dz=Math.cos(az)*Math.cos(lat)*ws-style.lean*dy;
  // The roots descend behind the ear, not as a circular disk between
  // pinna and cheek. The lower edge actually recedes into the scalp.
  const lower=Math.max(0,Math.min(1,(-dy/hs-.12)/.63)),recede=(style.lobeRecess??0)*lower*lower*(3-2*lower);
  const joint=style.templeJoin;
  const front=joint?Math.max(0,Math.min(1,dz/ws)):0;
  const lift=joint?Math.max(0,Math.min(1,(dy+joint.fade)/joint.fade)):0;
  const link=front*front*lift*lift*(3-2*lift);
  return new Vector3(side*(x-style.inset-recede-e.flare*.38*dz+e.tilt*dy+Math.sin(az)*Math.cos(lat)*thickness),y+dy+(style.centerShift?.[0]??0)+link*(joint?.rise??0),z+dz+(style.centerShift?.[1]??0)+link*(joint?.advance??0));
 },true);
}
