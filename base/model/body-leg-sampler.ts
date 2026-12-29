/**
 * Proposed reusable source sampling adapter; prospective placement base/model/body-leg-sampler.ts.
 * Exact shared Figure.leg shape. Defaults are historical Willow 36x44; no new geometry family,
 * no QEM, and reference-supported mode retains both sampled true boundary rings/normals.
 * Existing skin weights may be reused at sourceIndex only if the weight rule/rig remain fixed.
 */
import type {Figure} from "./body";
import {grid} from "./form";
import type {Stamp} from "./sculpt";
export type LegSampling={radial?:number;longitudinal?:number};
export type LegReference={
  radial:number;longitudinal:number;position:ArrayLike<number>;normal:ArrayLike<number>;
};
export function sampleBodyLeg(
  fig:Figure,side:1|-1,lo:number,hi:number,grow=0,
  sampling:LegSampling={},reference?:LegReference
):{stamp:Stamp;sourceIndex?:number[]}{
  const nu=sampling.radial??36,nv=sampling.longitudinal??44;
  if(!Number.isInteger(nu)||nu<3||!Number.isInteger(nv)||nv<1||!Number.isFinite(lo)||!Number.isFinite(hi)||!(hi>lo)||!Number.isFinite(grow))throw Error("Invalid leg sampling");
  const stamp=grid(nu,nv,(u,v)=>fig.leg(side,lo+(hi-lo)*v,u*2*Math.PI,grow),true);
  if(!reference)return {stamp};
  const r=reference.radial,m=reference.longitudinal;
  if(r!==nu||m%nv!==0||reference.position.length!==3*(r+1)*(m+1)||reference.normal.length!==reference.position.length)throw Error("Sampling changes protected reference interface or station correspondence");
  const sourceIndex=Array.from({length:(nu+1)*(nv+1)},(_,i)=>Math.floor(i/(nu+1))*m/nv*(r+1)+i%(nu+1));
  const ends=[...Array.from({length:nu+1},(_,i)=>i),...Array.from({length:nu+1},(_,i)=>nv*(nu+1)+i)];
  for(const i of ends)for(let k=0;k<3;k++){
    const a=i*3+k,b=sourceIndex[i]*3+k;
    if(Math.fround(stamp.position[a])!==Math.fround(reference.position[b]))throw Error("New shape moved a protected leg boundary");
    stamp.normal[a]=reference.normal[b];
  }
  return {stamp,sourceIndex};
}
