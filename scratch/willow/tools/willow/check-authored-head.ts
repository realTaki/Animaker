import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';import {readFile,writeFile} from 'node:fs/promises';
import * as T from 'three';
import {buildHeadStudy} from '../../model/head';
import {buildAuthoredHead,authoredHeadInventory,authoredLowCage} from '../../model/authored-head';
import {physicalExpressionHead} from '../../model/expression';
import record from '../../profile/head-authoring-r46b.json';
import {applySparseDelta} from '../../../../base/neutral-study/editable-asset.mjs';
const H=(a:Uint8Array)=>createHash('sha256').update(a).digest('hex'),B=(a:ArrayBufferView)=>Buffer.from(a.buffer,a.byteOffset,a.byteLength);
const A=await buildHeadStudy(2,true),C=buildAuthoredHead();assert.equal(C.name,A.name);assert.equal(A.children.length,C.children.length);
let arrays=0,scalarCount=0,morphs=0,maximumMaterialColorDelta=0;const parts=[];
function attr(a:T.BufferAttribute,b:T.BufferAttribute,label:string){
 assert.equal(a.array.constructor,b.array.constructor,label);assert.equal(a.itemSize,b.itemSize,label);assert.equal(a.normalized,b.normalized,label);assert.equal(a.name,b.name,label);assert.deepEqual(B(b.array),B(a.array),label);arrays++;scalarCount+=a.array.length;
}
const material=(m:T.MeshBasicMaterial|T.MeshStandardMaterial)=>({kind:m.type,color:m.color.toArray(),side:m.side,vertexColors:m.vertexColors,opacity:m.opacity,transparent:m.transparent,depthWrite:m.depthWrite,depthTest:m.depthTest,alphaTest:m.alphaTest,visible:m.visible,name:m.name,userData:m.userData,...(m instanceof T.MeshStandardMaterial?{roughness:m.roughness,metalness:m.metalness}:{})});
for(let i=0;i<A.children.length;i++){
 const a=A.children[i] as T.Mesh,b=C.children[i] as T.Mesh;assert(a instanceof T.Mesh&&b instanceof T.Mesh);assert.equal(a.name,b.name);
 const g=a.geometry,h=b.geometry;assert.deepEqual(Object.keys(h.attributes),Object.keys(g.attributes));assert.deepEqual(Object.keys(h.morphAttributes),Object.keys(g.morphAttributes));
 for(const k of Object.keys(g.attributes))attr(g.attributes[k] as T.BufferAttribute,h.attributes[k] as T.BufferAttribute,a.name+' '+k);
 assert(g.index&&h.index);attr(g.index,h.index,a.name+' index');assert.deepEqual(h.groups,g.groups);assert.deepEqual(h.drawRange,g.drawRange);assert.equal(h.morphTargetsRelative,g.morphTargetsRelative);
 for(const [k,list]of Object.entries(g.morphAttributes)){assert.equal(h.morphAttributes[k].length,list.length);list.forEach((v,j)=>{attr(v as T.BufferAttribute,h.morphAttributes[k][j] as T.BufferAttribute,a.name+' '+k+' '+v.name);morphs++;});}
 assert.deepEqual(b.position.toArray(),a.position.toArray());assert.deepEqual(b.quaternion.toArray(),a.quaternion.toArray());assert.deepEqual(b.scale.toArray(),a.scale.toArray());assert.equal(b.visible,a.visible);assert.deepEqual(b.userData,a.userData);
 // Original branch on arm64 has one-ULP differences in procedural
 // linear color conversion versus the frozen numeric asset. Only this
 // RGB field may differ by <=4 eps and must remain identical at Float32.
 // Every other material field and all actual geometry remain exact.
 const {color:bc,...br}=material(b.material as any),{color:ac,...ar}=material(a.material as any);
 assert.deepEqual(br,ar);assert.deepEqual(Float32Array.from(bc),Float32Array.from(ac));
 for(let j=0;j<ac.length;j++){const d=Math.abs(ac[j]-bc[j]);assert(d<=4*Number.EPSILON,a.name+' RGB material conversion');maximumMaterialColorDelta=Math.max(maximumMaterialColorDelta,d);}
 if(a.morphTargetDictionary){assert.deepEqual(b.morphTargetDictionary,a.morphTargetDictionary);assert.deepEqual(b.morphTargetInfluences,a.morphTargetInfluences);}
 parts.push({name:a.name,positionsSHA:H(B(g.attributes.position.array)),indexSHA:H(B(g.index.array)),actualEndpointNames:Object.fromEntries(Object.entries(g.morphAttributes).map(([k,l])=>[k,l.map(v=>v.name)]))});
}
// Actual accepted sculpted low surface and two truly authored low endpoints.
// ClosedSmile and CalmGaze are the real high-only authored targets, not
// fabricated low control sets.
const low=authoredLowCage(),l=physicalExpressionHead(0).geometry;
assert.deepEqual(B(Float32Array.from(low.vertices.flat())),B(l.attributes.position.array));
assert.deepEqual(low.faces.flatMap(f=>f.slice(1,-1).flatMap((_,i)=>[f[0],f[i+1],f[i+2]])),Array.from(l.index!.array));
const lowBase=Float64Array.from(low.vertices.flat());
for(const name of ['Joy','Blink']){const v=l.morphAttributes.position.find(a=>a.name===name)!;assert(v);assert.deepEqual(B(Float32Array.from(applySparseDelta(lowBase,record.lowEndpoints[name]))),B(v.array));}
const inv=authoredHeadInventory();assert.equal(inv.lowVertexIds.length,810);assert.equal(inv.highVertexIds.length,12362);assert.equal(inv.partIds.length,30);
assert.deepEqual(inv.poseIds,['neutral','Joy','Blink','ClosedSmile','CalmGaze','GazeUp']);
const source=await readFile('scratch/willow/profile/head-authoring-r46b.json');
const report={origin:inv.origin,maximumMaterialColorDelta,parts:parts.length,typedArrays:arrays,scalarCount,morphTypedArrays:morphs,actualLowVertices:inv.lowVertexIds.length,actualHighVertices:inv.highVertexIds.length,actualLowEndpoints:['Joy','Blink'],highOnlyEndpoints:record.profile.highOnlyEndpointControls,sourceRecordSHA256:H(source),partReceipts:parts};
await writeFile('dist/willow/authoring-raw-equivalence.json',JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify({...report,partReceipts:undefined},null,2));
