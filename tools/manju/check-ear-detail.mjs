import assert from 'node:assert/strict';
import * as T from 'three';
import {makeOrbitalBust} from '../../reference/manju/semantic-face.mjs';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
const cfg={clothes:false,withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,faceSculpt:'balanced',eyeSculpt:'aperture',eyeInkStudy:true};
const A=makeOrbitalBust(cfg).root,B=makeOrbitalBust({...cfg,earLobeStudy:'rim',earInkStudy:'topology'}).root;
const a=A.children.find(o=>o.name==='head').geometry,b=B.children.find(o=>o.name==='head').geometry;
assert.deepEqual(a.index.array,b.index.array);assert.equal(a.attributes.position.count,b.attributes.position.count);
let changed=0,max=0;
const P=a.attributes.position.array,Q=b.attributes.position.array;
for(let i=0;i<P.length;i+=3){
 const d=Math.hypot(Q[i]-P[i],Q[i+1]-P[i+1],Q[i+2]-P[i+2]);
 if(d>1e-6){changed++;max=Math.max(max,d);assert(Math.abs(P[i])>.28&&Math.abs(P[i])<.45&&P[i+1]>.19&&P[i+1]<.31&&Math.abs(P[i+2])<.11,'ear field escaped the anatomical patch')}
}
assert(changed>400&&changed<800);assert(max<.04);
for(const s of [-1,1]){
 const skin=projectedSampler(b,[2,1,0],s);
 const triangles=[],p0=b.attributes.position,I=b.index.array;
 for(let i=0;i<I.length;i+=3){const P=[0,1,2].map(k=>new T.Vector3().fromBufferAttribute(p0,I[i+k]));if(P.some(p=>s*p.x>.27&&p.y>.16&&p.y<.46&&Math.abs(p.z)<.17))triangles.push(new T.Triangle(...P))}
 const meshes=B.children.filter(o=>o.name.startsWith('physical ear ring line '+s+' ')||o.name==='physical ear fork line '+s);
 assert.equal(meshes.length,4);
 for(const o of meshes){
  const p=o.geometry.attributes.position;assert.equal(p.count,81*7);
  const gap=[],distance=[];
  for(let j=0;j<81;j++){
   let x=0,y=0,z=0;
   for(let k=0;k<6;k++){const i=j*7+k;x+=p.getX(i)/6;y+=p.getY(i)/6;z+=p.getZ(i)/6}
   const q=skin(z,y);assert(q!==null);gap.push(s*(x-q));const v=new T.Vector3(x,y,z),near=new T.Vector3();let d=Infinity;for(const t of triangles)d=Math.min(d,t.closestPointToPoint(v,near).distanceTo(v));distance.push(d)
  }
  const lo=Math.min(...gap),hi=Math.max(...gap),maxDistance=Math.max(...distance);
  console.log(o.name,'centroid side gap',lo,hi,'max true surface distance',maxDistance);
  // Outer ear topology path may be hidden behind the outward projection
  // of a real fold, so nearest actual triangle distance is the true gate.
  assert(maxDistance<.006,'Physical ink path lost actual skin triangle attachment');
  if(!o.name.endsWith(' 1'))assert(lo>-.003&&hi<.009,'Inner ear ink path lost side skin attachment');
 }
}
console.log('ear only actual head positions',changed,max);
