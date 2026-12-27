import assert from 'node:assert/strict';
import {makeOrbitalBust} from '../../reference/manju/semantic-face.mjs';
// Optional eye candidate: topology and component identity, no camera or
// output window in the transform. Full strict/collision/readback tests
// are separate because they inspect physically exported triangles/morphs.
const opts={clothes:false,withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,faceSculpt:'balanced'};
for(const pose of [{},{eyeOpen:.28},{eyeOpen:.10},{mouthOpen:1.4},{mouthOpen:2}]){
 const A=makeOrbitalBust({...opts,...pose,eyeSculpt:true}).root;
 const B=makeOrbitalBust({...opts,...pose,eyeSculpt:'aperture',eyeInkStudy:true}).root;
 assert.equal(A.children.length,B.children.length);
 let changedHead=0,max=0;
 for(const [i,p] of A.children.entries()){
  const q=B.children[i];assert.equal(p.name,q.name);
  if(!p.isMesh)continue;
  const X=p.geometry.attributes.position,Y=q.geometry.attributes.position;
  assert.equal(X.count,Y.count);assert.deepEqual(p.geometry.index?.array,q.geometry.index?.array);
  for(let j=0;j<X.count;j++){
   const dx=Y.getX(j)-X.getX(j),dy=Y.getY(j)-X.getY(j),dz=Y.getZ(j)-X.getZ(j);
   const e=Math.hypot(dx,dy,dz);assert(Number.isFinite(e));
   if(p.name==='head'&&e>1e-6){changedHead++;max=Math.max(max,e);assert(X.getY(j)>.19&&X.getY(j)<.51&&X.getZ(j)>.06,'field spread outside eye neighborhood')}
   if(p.name==='head'&&X.getY(j)<.19)assert(e<1e-7,'jaw/neck changed');
  }
 }
 assert(changedHead>500&&changedHead<2000);assert(max<.045);
 console.log('actual fixed eye candidate',pose,changedHead,max);
}
