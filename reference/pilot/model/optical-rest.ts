import type {BufferGeometry} from 'three';
import {mapRestGeometry} from '../../../base/model/rest-frame-geometry';
import {stationaryTranslation} from '../../../base/model/stationary-translation';
import form from '../profile/pilot-form.json';
const a=form.opticalRest, mm=.001;
const S=(a:number,b:number,x:number)=>{const t=Math.min(1,Math.max(0,(x-a)/(b-a)));return t*t*(3-2*t);};
const band=(r:number[],x:number)=>S(r[0]*mm,r[1]*mm,x)*(1-S(r[2]*mm,r[3]*mm,x));
const support=(x:number,y:number,z:number)=>band(a.sideBandMm,Math.abs(x))*band(a.heightBandMm,y)*band(a.depthBandMm,z);
const retreat=stationaryTranslation({axis:2,distance:-a.backMm*mm,derivativeStep:.00001,weight:support});
const grow=stationaryTranslation({axis:1,distance:-a.loweringMm*mm,derivativeStep:.00001,weight:(x,y,z)=>support(x,y,z)*(1-S(a.verticalRampMm[0]*mm,a.verticalRampMm[1]*mm,y))});
export function artOrbitPoint(x:number,y:number,z:number){return grow.point(...retreat.point(x,y,z));}
function frame(x:number,y:number,z:number,nx:number,ny:number,nz:number){
 const [p,n]=retreat.frame(x,y,z,nx,ny,nz);return grow.frame(...p,...n);
}
export const applyArtOrbit=(g:BufferGeometry)=>mapRestGeometry(g,frame);
