import cage from '../profile/pilot-neutral-quads.json';
import form from '../profile/pilot-form.json';
import {evaluateCage} from '../../../base/model/editable-cage';
import {bilateralWidthChart,supportedDepthTravel} from '../../../base/model/supported-depth-travel';
import type {Sculpt} from '../../../base/model/sculpt';
import {artOrbitPoint} from './optical-rest';
import {authoredTemple} from './temporal-rest';
const s=(lo:number,hi:number,v:number)=>{const t=Math.max(0,Math.min(1,(v-lo)/(hi-lo)));return t*t*(3-2*t);};
const band=(p:number[],v:number)=>s(p[0],p[1],v)*(1-s(p[2],p[3],v));

/** One rest-space edit for the entire family of upper temple strands. Calibrate
 * against the final shaped neutral skull, not the pre-fit tracing surface. */
export function travelUpperGroom(piece:Sculpt){
 const cfg=form.hair.upperTempleTravel;
 const live={...cage,vertices:cage.vertices.map(p=>artOrbitPoint(...authoredTemple.point(p[0],p[1],p[2])))};
 const {geometry:g}=evaluateCage(live,1);
 const support=bilateralWidthChart(g,cfg.supportGrid);g.dispose();
 const weight=(x:number,y:number,z:number)=>band(cfg.heightM,y)*s(cfg.lateralM[0],cfg.lateralM[1],Math.abs(x))*band(cfg.anteriorM,z);
 const edit=supportedDepthTravel(support,{depth:cfg.depthM,gap:cfg.preservedGapM,softness:cfg.compressionSoftnessM,derivativeStep:.000025,minDet:.07,weight});
 const p=piece.position,n=piece.normal;for(let i=0;i<p.length;i+=3){
  const [q,m]=edit.frame(p[i],p[i+1],p[i+2],n[i],n[i+1],n[i+2]);
  for(let k=0;k<3;k++){p[i+k]=q[k];n[i+k]=m[k];}
 }
}
