import type {BufferGeometry} from 'three';
import {triangleFront} from './triangle-surface';
export type MorphEnvelope={clearance:number;maximumLift:number;substeps:number};
/** A keyframe can be clear while a linearly interpolated glTF triangle crosses
 * a bulging obstacle. Correct sampled triangle interiors and edge midpoints
 * in a shared +Z rest chart, not just isolated vertices at the stored keys.
 * Positions at both bounding keys receive the same bounded local correction;
 * independent three-dimensional collision tests remain the acceptance gate. */
export function guardMorphEnvelope(lid:BufferGeometry,obstacle:BufferGeometry,cfg:MorphEnvelope){
 const {clearance,maximumLift,substeps}=cfg;
 if(!([clearance,maximumLift].every(Number.isFinite)&&clearance>0&&maximumLift>=clearance&&Number.isInteger(substeps)&&substeps>=2))throw Error('Invalid morph clearance guard');
 if(lid.morphTargetsRelative)throw Error('Expected absolute authored morph targets');
 const states=[lid.getAttribute('position'),...(lid.morphAttributes.position??[])],idx=lid.getIndex();
 if(states.some(v=>v.count!==states[0].count)||states.length<2||!idx)throw Error('Expected indexed matching morph poses');
 const raised=states.map(v=>new Float64Array(v.count)),sample=triangleFront(obstacle);
 let deepest=0,clippedSamples=0;
 for(let k=0;k+1<states.length;k++){
  const A=states[k],B=states[k+1];
  for(let i=0;i<=substeps;i++){const t=i/substeps,x=new Float64Array(A.count),y=x.slice(),z=x.slice();
   for(let n=0;n<A.count;n++){x[n]=A.getX(n)*(1-t)+B.getX(n)*t;y[n]=A.getY(n)*(1-t)+B.getY(n)*t;z[n]=A.getZ(n)*(1-t)+B.getZ(n)*t;}
   function pick(a:number,b:number,c:number,wa:number,wb:number,wc:number){const v=sample(x[a]*wa+x[b]*wb+x[c]*wc,y[a]*wa+y[b]*wb+y[c]*wc);if(v===null)return;
    const miss=v+clearance-z[a]*wa-z[b]*wb-z[c]*wc;if(miss<=0)return;
    deepest=Math.max(deepest,miss);if(miss>maximumLift)clippedSamples++;
    const delta=Math.min(maximumLift,miss);
    for(const [n,w] of [[a,wa],[b,wb],[c,wc]])if(w>0){if(t<1)raised[k][n]=Math.max(raised[k][n],delta);if(t>0)raised[k+1][n]=Math.max(raised[k+1][n],delta);}
   }
   for(let n=0;n<A.count;n++)pick(n,n,n,1,0,0);
   for(let n=0;n<idx.count;n+=3){const a=idx.getX(n),b=idx.getX(n+1),c=idx.getX(n+2);
    pick(a,b,c,1/3,1/3,1/3);pick(a,b,c,.5,.5,0);pick(a,b,c,0,.5,.5);pick(a,b,c,.5,0,.5);}
  }
 }
 let changed=0;for(let k=0;k<states.length;k++){const v=states[k];for(let n=0;n<v.count;n++)if(raised[k][n]>0){v.setZ(n,v.getZ(n)+raised[k][n]);changed++;}v.needsUpdate=true;}
 lid.computeBoundingSphere();return {changed,deepest,clippedSamples};
}
