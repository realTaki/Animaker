import assert from 'node:assert/strict';import * as T from 'three';import {writeFile,mkdir} from 'node:fs/promises';import {join} from 'node:path';
import {physicalGarmentSurfaces} from '../../reference/manju/garment-clearance.mjs';
import {makeLayeredHair} from '../../reference/manju/layered-hair.mjs';
import {makeOrbitalBust} from '../../reference/manju/semantic-face.mjs';
import {projectedSampler} from '../../base/neutral-study/projected-anchor.mjs';
const fringeStudy=process.argv.find(x=>x.startsWith('--fringe='))?.split('=')[1]||null,fringeFlow=process.argv.find(x=>x.startsWith('--fringe-flow='))?.split('=')[1]||null,crownForm=process.argv.find(x=>x.startsWith('--crown-form='))?.split('=')[1]||null,fringeTaper=process.argv.find(x=>x.startsWith('--fringe-taper='))?.split('=')[1]||null,glintStudy=process.argv.find(x=>x.startsWith('--glint-study='))?.split('=')[1]||null;
const neckTone=process.argv.find(x=>x.startsWith('--neck-tone='))?.split('=')[1]||false,jawInk=process.argv.includes('--jaw-ink'),jaw=process.argv.includes('--jaw-fit'),cheek=process.argv.includes('--cheek-fit'),faceted=process.argv.includes('--eye-faceted'),aperture=process.argv.includes('--eye-aperture')||faceted,ink=faceted?'faceted':process.argv.includes('--eye-ink'),ear=process.argv.find(x=>x.startsWith('--ear-lobe='))?.split('=')[1]||false,earInk=process.argv.includes('--ear-ink-topology')?'topology':process.argv.includes('--ear-ink');
const useFace=['observed43','observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy),{root,data}=makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:['observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy),faceSculpt:useFace?'balanced':false,eyeSculpt:faceted?'faceted':aperture?'aperture':useFace,eyeInkStudy:ink,earLobeStudy:ear,earInkStudy:earInk,cheekStudy:cheek,jawStudy:jaw,neckToneStudy:neckTone,jawInkStudy:jawInk}),head=root.children.find(o=>o.name==='head'),frozenHead=aperture?makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false,faceSculpt:'balanced',eyeSculpt:true}).root.children.find(o=>o.name==='head').geometry:null,frozenSideHead=cheek?makeOrbitalBust({withMouth:true,withEars:true,earOffset:[.038,-.020],earFork:1,earRetopo:true,clothes:false,faceSculpt:useFace?'balanced':false,eyeSculpt:faceted?'faceted':aperture?'aperture':useFace,eyeInkStudy:ink,earLobeStudy:ear,earInkStudy:earInk}).root.children.find(o=>o.name==='head').geometry:null,L=makeLayeredHair({fringeStudy,headGeometry:frozenHead??head.geometry,garmentRoot:root,sideHeadGeometry:frozenSideHead,fringeFlow,crownForm,fringeTaper,glintStudy,frontLockShape:process.argv.includes('--front-lock-shape')?'collar-clear':null,rearReturnShape:process.argv.includes('--rear-return-shape')?'short-return':null}),skin=projectedSampler(head.geometry);
const P=L.records.map(q=>{const a=q.mesh.geometry.attributes.position;return Array.from({length:a.count},(_,i)=>[a.getX(i),a.getY(i),a.getZ(i)])}),F=L.records.map(q=>{const ix=q.mesh.geometry.index.array;return Array.from({length:ix.length/3},(_,i)=>[ix[i*3],ix[i*3+1],ix[i*3+2]])}),report=[];
let min=Infinity,degenerate=0;
for(const q of L.records){
 const {data,name,layer}=q;let deg=0,areaMin=Infinity,facingClip=0,clipMax=0,visibleTest=0;
 for(const f of data.faces){const a=new T.Vector3(...data.vertices[f[0]]);for(let j=1;j<f.length-1;j++){const b=new T.Vector3(...data.vertices[f[j]]).sub(a),c=new T.Vector3(...data.vertices[f[j+1]]).sub(a),A=b.cross(c).length()/2;areaMin=Math.min(areaMin,A);if(A<1e-12)deg++}}
 min=Math.min(min,areaMin);degenerate+=deg;
 // Anatomical front clearance is tested only where a front lock can clip
 // visible forehead/face, not on intentional root/scalp or posterior layers.
 for(const [x,y,z] of data.vertices){
  if(layer==='scalp'||y<.24||y>.68||z<.17||Math.abs(x)>.36)continue;
  const face=skin(x,y);if(face===null||face<.15)continue;visibleTest++;
  if(z<face-.003&&z>face-.09){facingClip++;clipMax=Math.max(clipMax,face-z)}
 }
 report.push({name,layer,vertices:data.vertices.length,faces:data.faces.length,minimumTriangleArea:areaMin,degenerate:deg,visibleTest,facingClip,clipMax_H:clipMax,stations:data.stations??0,around:data.around??0,volume:data.volume});
}
assert.equal(degenerate,0,'Degenerate solid ribbon geometry');
const owned=new Set(L.records.map(q=>q.mesh));let details=0,detailTri=0,detailMinimum=Infinity,detailBad=0;
L.root.traverse(o=>{
 if(!o.isMesh||owned.has(o))return;
 details++;const p=o.geometry.attributes.position,ix=o.geometry.index?.array??Array.from({length:p.count},(_,i)=>i);
 for(let i=0;i<ix.length;i+=3){const a=new T.Vector3().fromBufferAttribute(p,ix[i]),b=new T.Vector3().fromBufferAttribute(p,ix[i+1]),c=new T.Vector3().fromBufferAttribute(p,ix[i+2]);const ar=b.sub(a).cross(c.sub(a)).length()/2;detailMinimum=Math.min(detailMinimum,ar);if(!Number.isFinite(ar)||ar<=1e-12)detailBad++;detailTri++}
});assert.equal(detailBad,0,'Degenerate hair surface decoration');

// The same hair data is independent of camera longitude.
const sha=L.records.map(q=>q.mesh.geometry.attributes.position.array.slice());let camera=new T.OrthographicCamera(-1,1,1,-1,.02,50);for(let yaw=0;yaw<360;yaw+=5){let a=yaw*Math.PI/180;camera.position.set(5*Math.sin(a),0,5*Math.cos(a));camera.lookAt(0,0,0);camera.updateMatrixWorld();for(const [i,q] of L.records.entries())assert.deepEqual(q.mesh.geometry.attributes.position.array,sha[i])}
const path=process.argv[2];if(path){await mkdir(path,{recursive:true});await writeFile(join(path,'mesh-audit-input.json'),JSON.stringify({names:L.records.map(q=>q.name),P,F,report}));const hp=head.geometry.attributes.position,hi=head.geometry.index.array;await writeFile(join(path,'head-labels.json'),JSON.stringify(data.high.labels));await writeFile(join(path,'head-geometry.json'),JSON.stringify({vertices:Array.from({length:hp.count},(_,i)=>[hp.getX(i),hp.getY(i),hp.getZ(i)]),faces:Array.from({length:hi.length/3},(_,i)=>[hi[3*i],hi[3*i+1],hi[3*i+2]])}));await writeFile(join(path,'hair-geometry-audit.json'),JSON.stringify({meshCount:report.length,minTriArea:min,degenerates:degenerate,details,detailTri,detailMinimum,report},null,2))}
if(path&&['observed44','observed45','observed47','observed48','observed51','observed52','observed53','observed54','observed55','observed56','observed57','observed65' ,'observed67'].includes(fringeStudy)){
 const parts=physicalGarmentSurfaces(root).map(({name,geometry:g})=>({name,P:Array.from({length:g.attributes.position.count},(_,i)=>[g.attributes.position.getX(i),g.attributes.position.getY(i),g.attributes.position.getZ(i)]),F:Array.from({length:g.index.array.length/3},(_,i)=>[g.index.array[i*3],g.index.array[i*3+1],g.index.array[i*3+2]])}));
 await writeFile(join(path,'garment-geometry.json'),JSON.stringify(parts));
}
console.log({meshes:report.length,minTriArea:min,degenerate,details,detailTri,detailMinimum,visibleFrontCollisionCandidates:report.filter(x=>x.facingClip).map(q=>[q.name,q.facingClip,q.clipMax_H])})

if(path&&glintStudy){
 const ownedNames=new Map(L.records.map((q,i)=>[q.name,i])),records=[];L.root.traverse(o=>{if(!o.isMesh||!o.name.endsWith(' / surface pigment glint'))return;const name=o.name.slice(0,-' / surface pigment glint'.length),parent=ownedNames.get(name),g=o.geometry,A=g.attributes.position,I=g.index?.array,C=g.attributes.color,N=g.attributes.normal;if(parent===undefined||!I||!C||!N||o.material.transparent||o.material.opacity!==1||!o.material.vertexColors)throw Error('Invalid actual continuous pigment');records.push({name,parent,P:Array.from({length:A.count},(_,i)=>[A.getX(i),A.getY(i),A.getZ(i)]),F:Array.from({length:I.length/3},(_,i)=>[I[3*i],I[3*i+1],I[3*i+2]]),C:Array.from(C.array),N:Array.from(N.array),opaque:true});});records.sort((a,b)=>a.parent-b.parent);if(records.length!==40)throw Error('Expected actual forty continuous pigment meshes');await writeFile(join(path,'glint-pigment-audit.json'),JSON.stringify(records));
}
