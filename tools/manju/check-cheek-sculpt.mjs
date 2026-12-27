import assert from 'node:assert/strict';
import {makeOrbitalBust} from '../../reference/manju/semantic-face.mjs';
import {lateralCheekPoint} from '../../reference/manju/cheek-sculpt.mjs';
const defaults={withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false,faceSculpt:'balanced',eyeSculpt:'faceted',eyeInkStudy:'faceted',earLobeStudy:'rim',earInkStudy:'topology'};
const poses=[{}, {eyeOpen:.28},{eyeOpen:.1},{mouthOpen:1.4},{mouthOpen:2}];
for(const q of poses){
 const A=makeOrbitalBust({...defaults,...q}),B=makeOrbitalBust({...defaults,...q,cheekStudy:true});
 const a=A.root.children.find(x=>x.name==='head').geometry,b=B.root.children.find(x=>x.name==='head').geometry;
 assert.deepEqual(a.index.array,b.index.array);assert.deepEqual(A.data.high.labels,B.data.high.labels);let changed=0,max=0,protectedCount=0;
 for(let i=0;i<a.attributes.position.count;i++){
  const p=a.attributes.position,q=b.attributes.position,u=[p.getX(i),p.getY(i),p.getZ(i)],v=[q.getX(i),q.getY(i),q.getZ(i)];
  assert.equal(u[1],v[1]);assert.equal(u[2],v[2]);assert(Math.abs(v[0])<=Math.abs(u[0])+1e-8);
  const d=Math.abs(u[0]-v[0]);if(d>0)changed++;max=Math.max(max,d);
  if(/eye|mouth/.test(A.data.high.labels[i])){assert.equal(d,0);protectedCount++}
 }
 assert.equal(protectedCount,1280);assert(changed>1000&&max<=.032001&&max>=.031999);
 // Field transforms symmetrically at a given anatomical location; it has
 // no camera input and no movement outside the targeted side cheek zone.
 assert.deepEqual(lateralCheekPoint([0,.2,.15]),[0,.2,.15]);
 const p=[.35,.25,.08],u=lateralCheekPoint(p),v=lateralCheekPoint([-p[0],p[1],p[2]]);assert.deepEqual(u,[-v[0],v[1],v[2]]);
 const eye=/^(left|right) (sclera|iris rim|red iris pigment|pupil|lower catchlight|upper eyeliner|fine lower lash|tapered outer wing|shorter lash spike|brow|lid crease|lower lash)$/;
 const X=A.root.children.filter(x=>x.isMesh&&eye.test(x.name)),Y=B.root.children.filter(x=>x.isMesh&&eye.test(x.name));assert(X.length>=16);assert.deepEqual(X.map(x=>x.name),Y.map(x=>x.name));
 for(const [i,x] of X.entries()){const y=Y[i];assert.deepEqual(x.geometry.attributes.position.array,y.geometry.attributes.position.array);assert.deepEqual(x.matrixWorld.elements,y.matrixWorld.elements)}
 console.log('fixed cheek, original indices and eye/mouth anchors:',JSON.stringify(q),changed,max,protectedCount)
}
