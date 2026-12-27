import assert from 'node:assert/strict';
import * as T from 'three';
import {createHash} from 'node:crypto';
import {makeExplicitBust} from '../../reference/manju/direct-mesh.mjs';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
const hash=a=>createHash('sha256').update(Buffer.from(a.buffer,a.byteOffset,a.byteLength)).digest('hex');
let sameTopology;
for(const shape of ['seed','sculpt','relaxed','dense']){
 const g=makeExplicitBust(shape);g.updateMatrixWorld(true);
 const head=g.children.find(o=>o.name==='head'),p=head.geometry.attributes.position;
 assert.equal(p.count,6865);assert(p.array.every(Number.isFinite));
 const ih=hash(head.geometry.index.array);if(sameTopology)assert.equal(ih,sameTopology);else sameTopology=ih;
 const ph=hash(p.array),ray=new T.Raycaster();
 const S=projectedSampler(head.geometry);
 for(const obj of g.children.filter(o=>o.name==='upper lip ink'||o.name.includes('sclera'))){
  const P=obj.geometry.attributes.position;let dif=[],missing=0;
  for(let i=0;i<P.count;i+=Math.max(1,Math.floor(P.count/24))){
   const v=new T.Vector3().fromBufferAttribute(P,i).applyMatrix4(obj.matrixWorld),z=S(v.x,v.y);
   if(z===null)missing++;else dif.push(v.z-z);
  }
  console.log({shape,anchor:obj.name,missing,min:Math.min(...dif),max:Math.max(...dif)});
  assert(missing===0&&Math.min(...dif)>-.004&&Math.max(...dif)<.04);
 }
 for(const side of [-1,1]){
  const sampler=projectedSampler(head.geometry,[2,1,0],side),ear=g.children.find(o=>o.name==='sloped ear pinna '+side),a=ear.geometry.attributes.position;let ds=[];
  for(let j=0;j<a.count;j+=Math.max(1,Math.floor(a.count/65))){
   const p=new T.Vector3().fromBufferAttribute(a,j).applyMatrix4(ear.matrixWorld),z=sampler(p.z,p.y);if(z!==null)ds.push(side*(p.x-z));
  }
  const embedded=ds.filter(x=>x<0).length,visible=ds.filter(x=>x>0).length;
  console.log({shape,ear:side,embedded,visible});assert(embedded>0&&visible>0);
 }
 const cam=new T.OrthographicCamera(-1,1,1,-1,.02,30);
 for(let deg=0;deg<360;deg+=5){let a=deg*Math.PI/180;cam.position.set(5*Math.sin(a),.2,5*Math.cos(a));cam.lookAt(0,.2,0);cam.updateMatrixWorld();assert.equal(hash(p.array),ph)}
 console.log({shape,vertexCount:p.count,indexHash:ih,positionHash:ph});
}
