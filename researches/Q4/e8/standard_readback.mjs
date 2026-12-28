import * as T from 'three';
import {GLTFLoader}from 'three/addons/loaders/GLTFLoader.js';
import {readFileSync,writeFileSync,mkdirSync}from'node:fs';import{createHash}from'node:crypto';import{join}from'node:path';import assert from'node:assert/strict';
// Only geometry/weights tested here. The actual software visual reader
// independently decodes full original texture pixels. Node PNG dimension
// adapter avoids any headless GPU/image renderer or external service.
globalThis.self=globalThis;globalThis.createImageBitmap=async b=>{const a=Buffer.from(await b.arrayBuffer());assert.equal(a.toString('hex',0,8),'89504e470d0a1a0a');return{width:a.readUInt32BE(16),height:a.readUInt32BE(20),close(){}}};
const sha=x=>createHash('sha256').update(x).digest('hex'),[dir,out]=process.argv.slice(2),inb=readFileSync(join(dir,'all-actual-motion.glb')),FZ=JSON.parse(readFileSync(join(dir,'freeze.json'),'utf8')),control=JSON.parse(readFileSync(join(dir,'clip-controls.json'),'utf8'));assert.equal(sha(inb),FZ.derived_glb_sha256);mkdirSync(out,{recursive:false});
const gltf=await new GLTFLoader().parseAsync(inb.buffer.slice(inb.byteOffset,inb.byteOffset+inb.byteLength),'');
const get=new Map();gltf.scene.traverse(o=>{if(o.isMesh){const a=gltf.parser.associations.get(o);if(a?.nodes!==undefined)get.set(a.nodes,o)}});
const nr=[...Array.from({length:12},(_,i)=>59+i),...Array.from({length:12},(_,i)=>72+i),196];
assert.equal(gltf.animations.length,FZ.original_animations+FZ.added_clips.length);
gltf.scene.updateMatrixWorld(true);
const head=gltf.scene.getObjectByName('Head');assert(head?.isBone);
const O=head.getWorldPosition(new T.Vector3()),Q=head.getWorldQuaternion(new T.Quaternion()).invert();
const meshes=nr.map(i=>{const m=get.get(i);assert(m?.isMesh,'source node '+i);return m;});
let offset=0;const meta=nr.map((id,k)=>{const m=meshes[k],V=m.geometry.attributes.position.count,F=m.geometry.index.array;const rec={id,name:m.name,V,T:F.length/3,offset,index_sha256:sha(Buffer.from(F.buffer,F.byteOffset,F.byteLength)),morphs:m.morphTargetInfluences?.length??0};offset+=V;return rec});
assert.equal(meta.filter(x=>x.morphs===3).length,14);assert.equal(meta.filter(x=>x.morphs===1).length,1);
const vec=new T.Vector3(),results=[];let maxW=0;
function weights(v){v=Math.max(0,Math.min(1,v))*3;const i=Math.min(Math.floor(v),2),f=v-i,w=[0,0,0];if(i)w[i-1]=1-f;w[i]=f;return w}
for(const [name,frames]of Object.entries(control)){
 const clip=gltf.animations.find(c=>c.name===name);assert(clip);const mix=new T.AnimationMixer(gltf.scene),a=mix.clipAction(clip);a.setLoop(T.LoopOnce,1);a.clampWhenFinished=true;a.play();
 let rows=[];
 for(let k=0;k<frames.length;k++){
  const r=frames[k];mix.setTime(Math.fround(k/12));gltf.scene.updateMatrixWorld(true);
  for(const m of meshes){if(m.isSkinnedMesh)m.skeleton.update()}
  const arr=new Float64Array(offset*3);
  for(let i=0;i<meshes.length;i++){
   const m=meshes[i],z=meta[i];if(z.morphs===3){const w=weights(r[z.id<72?'L':'R']);for(let j=0;j<3;j++)maxW=Math.max(maxW,Math.abs(m.morphTargetInfluences[j]-w[j]));}
   if(z.morphs===1)assert.equal(m.morphTargetInfluences[0],0);
   for(let j=0;j<z.V;j++){m.getVertexPosition(j,vec);vec.applyMatrix4(m.matrixWorld).sub(O).applyQuaternion(Q).toArray(arr,3*(z.offset+j));}
  }
  const file=name+'-'+String(k).padStart(2,'0')+'.f64';const bytes=Buffer.from(arr.buffer);writeFileSync(join(out,file),bytes);rows.push({id:r.id,k,file,sha256:sha(bytes)});
 }
 mix.stopAllAction();results.push({name,rows});
}
assert(maxW<2e-6);
writeFileSync(join(out,'receipt.json'),JSON.stringify({asset_sha256:sha(inb),mesh_contract:meta,actual_ordinary_morph_weight_max_difference:maxW,loaded_original_and_new_clips:gltf.animations.length,geometry_only_texture_adapter:true,frames:results},null,2)+'\n');console.log('actual standard readback',results.length,results.reduce((s,r)=>s+r.rows.length,0),'max weight',maxW)
