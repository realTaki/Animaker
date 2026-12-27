import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {makeOrbitalBust} from '../../reference/manju/semantic-face.mjs';
import {renderGeometryReceipt} from '../../reference/manju/render-receipt.mjs';
const defaults={withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false,faceSculpt:'balanced',eyeSculpt:'faceted',eyeInkStudy:'faceted',earLobeStudy:'rim',earInkStudy:'topology',cheekStudy:true,jawStudy:true};
function digest(C){const b=Buffer.alloc(C.length*4);for(let i=0;i<C.length;i++)b.writeFloatLE(C[i],4*i);return createHash('sha256').update(b).digest('hex')}
let neutralInk,neutralShadow;
for(const pose of [{},{eyeOpen:.1},{mouthOpen:2}]){
 const A=makeOrbitalBust({...defaults,...pose}),B=makeOrbitalBust({...defaults,...pose,neckToneStudy:'short',jawInkStudy:true});
 const a=A.root.children.find(o=>o.name==='head').geometry,b=B.root.children.find(o=>o.name==='head').geometry,ink=B.root.children.find(o=>o.name==='fixed mandibular surface rim');
 assert.deepEqual(a.attributes.position.array,b.attributes.position.array);assert.deepEqual(a.index.array,b.index.array);assert.deepEqual(a.attributes.normal.array,b.attributes.normal.array);
 const u=a.attributes.color.array,v=b.attributes.color.array,changed=[];
 for(let i=0;i<a.attributes.position.count;i++){
  const d=u.slice(i*3,i*3+3).some((x,k)=>x!==v[i*3+k]);if(d)changed.push(i);
  if(/eye|mouth|ear/.test(A.data.high.labels[i]))assert(!d,'fixed tone should not recolor eye, mouth or ear patches');
 }
 assert.equal(changed.length,1768);assert(ink);assert.equal(ink.geometry.attributes.position.count,791);assert.equal(ink.geometry.index.count/3,1344);
 const shadow=changed.flatMap(i=>Array.from(v.slice(i*3,i*3+3))),r=await renderGeometryReceipt(ink,[]);
 if(!neutralInk){neutralInk=r;neutralShadow=shadow;assert.equal(digest(v),'2bbc1235ccb9f139afa50cd290af6c83f3ffc80526dbec2dd03d27e47785d6ab');assert.equal(r.sha256,'10875323d10f932a4313e7213e6ad2c6d88fdfb2abf2a542c9ef9485e18c789f')}
 else{assert.deepEqual(r,neutralInk);assert.deepEqual(shadow,neutralShadow)}
 console.log('fixed neutral cast tone, existing true geometry and attached stroke:',JSON.stringify(pose),changed.length,r.sha256)
}
