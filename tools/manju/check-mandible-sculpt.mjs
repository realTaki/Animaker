import assert from 'node:assert/strict';
import {makeOrbitalBust} from '../../reference/manju/semantic-face.mjs';
import {mandiblePoint} from '../../reference/manju/jaw-sculpt.mjs';
const defaults={withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false,faceSculpt:'balanced',eyeSculpt:'faceted',eyeInkStudy:'faceted',earLobeStudy:'rim',earInkStudy:'topology',cheekStudy:true};
const poses=[{}, {eyeOpen:.10},{mouthOpen:2}];
for(const q of poses){
 const A=makeOrbitalBust({...defaults,...q}),B=makeOrbitalBust({...defaults,...q,jawStudy:true});
 const a=A.root.children.find(x=>x.name==='head').geometry,b=B.root.children.find(x=>x.name==='head').geometry;
 assert.deepEqual(a.index.array,b.index.array);assert.deepEqual(A.data.high.labels,B.data.high.labels);let changed=0,max=0,protectedCount=0;
 for(let i=0;i<a.attributes.position.count;i++){
  const p=a.attributes.position,q=b.attributes.position,u=[p.getX(i),p.getY(i),p.getZ(i)],v=[q.getX(i),q.getY(i),q.getZ(i)];
  assert.equal(u[0],v[0]);assert.equal(u[2],v[2]);assert(v[1]>=u[1]);const d=Math.abs(u[1]-v[1]);if(d>0)changed++;max=Math.max(max,d);
  if(/eye|mouth|ear/.test(A.data.high.labels[i])){assert.equal(d,0);protectedCount++}
 }
 assert.equal(protectedCount,2602);assert.equal(changed,419);assert(max<=.020483&&max>.02048);
 const eye=/^(left|right) (sclera|iris rim|red iris pigment|pupil|lower catchlight|upper eyeliner|fine lower lash|tapered outer wing|shorter lash spike|brow|lid crease|lower lash)$|physical (ear|oral|mouth)/;
 const X=A.root.children.filter(x=>x.isMesh&&eye.test(x.name)),Y=B.root.children.filter(x=>x.isMesh&&eye.test(x.name));assert(X.length>16);assert.deepEqual(X.map(x=>x.name),Y.map(x=>x.name));
 for(const [i,x] of X.entries()){const y=Y[i];assert.deepEqual(x.geometry.attributes.position.array,y.geometry.attributes.position.array);assert.deepEqual(x.matrixWorld.elements,y.matrixWorld.elements)}
 console.log('fixed mandible, original indices and eye/mouth/ear anchor slots:',JSON.stringify(q),changed,max,protectedCount)
}
assert.deepEqual(mandiblePoint([.12,.05,.25]),[-mandiblePoint([-.12,.05,.25])[0],mandiblePoint([-.12,.05,.25])[1],.25]);
assert.deepEqual(mandiblePoint([.12,.095,.25]),[.12,.095,.25]);
