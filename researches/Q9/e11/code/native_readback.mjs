// Actual stock ordinary Three.js GLTFLoader readback. No render, source mesh or private donor asset.
import fs from 'node:fs';
import crypto from 'node:crypto';
import path from 'node:path';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const [repo,expo,fit,out]=process.argv.slice(2);assert(repo&&expo&&fit&&out);assert(!fs.existsSync(out));fs.mkdirSync(out);
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const lock=JSON.parse(fs.readFileSync(path.join(expo,'native-freeze.json')));for(const [f,h]of Object.entries(lock.files))assert.equal(sha(fs.readFileSync(path.join(expo,f))),h)
const C=JSON.parse(fs.readFileSync(new URL('../config.json',import.meta.url)));
for(const [f,h]of [['build/three.module.js',C.threeModuleSHA256],['build/three.core.js',C.threeCoreSHA256],['examples/jsm/loaders/GLTFLoader.js',C.gltfLoaderSHA256]])assert.equal(sha(fs.readFileSync(path.join(repo,'node_modules/three',f))),h);
assert.equal(sha(fs.readFileSync(path.join(path.dirname(expo),'retarget-private.json'))),lock.retarget_private_sha256);
const T=await import(pathToFileURL(path.join(repo,'node_modules/three/build/three.module.js')));const{GLTFLoader}=await import(pathToFileURL(path.join(repo,'node_modules/three/examples/jsm/loaders/GLTFLoader.js')))
assert.equal(T.REVISION,'179')
const meta=JSON.parse(fs.readFileSync(path.join(expo,'map-private.json')));const RT=JSON.parse(fs.readFileSync(path.join(path.dirname(expo),'retarget-private.json')))
let report={three:T.REVISION,candidates:{}}
for (const arm of ['A','B']){
 const bytes=fs.readFileSync(path.join(expo,arm+'.glb'));const phases=[null,...RT.poses],rows=[];
 for(let k=0;k<phases.length;k++){
  const pose=phases[k], g=await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),'');g.scene.updateMatrixWorld(true)
  if(pose){const m=new T.AnimationMixer(g.scene),clip=g.animations.find(x=>x.name===pose.action+'-held-key-samples');assert(clip&&clip.tracks.length===20);const action=m.clipAction(clip);action.setLoop(T.LoopOnce,1);action.clampWhenFinished=true;action.play();m.setTime(pose.time);}
  g.scene.updateMatrixWorld(true);let objs=[];g.scene.traverse(o=>{if(o.isMesh)objs.push(o)});assert.equal(objs.length,meta[arm].primitive_count)
  let P=new Float64Array(meta[arm].global_vertex_count*3),faces=[],vis=new Set;
  for(const [i,{name,global_ids}] of meta[arm].mappings.entries()){
   const o=objs[i];assert(o.isSkinnedMesh&&o.geometry.attributes.position.count===global_ids.length);o.skeleton.update();assert(o.skeleton.bones.length===20);
   const at=o.geometry.attributes;assert(at.normal&&at.uv&&at.skinIndex&&at.skinWeight);
   for(let j=0;j<global_ids.length;j++){const v=new T.Vector3();o.getVertexPosition(j,v).applyMatrix4(o.matrixWorld);let n=global_ids[j];assert(!vis.has(n));vis.add(n);P.set([v.x*1000,v.y*1000,v.z*1000],n*3);}
   const ix=o.geometry.index.array;for(const x of ix)faces.push(global_ids[x]);
  }
  assert.equal(vis.size,meta[arm].global_vertex_count);assert.equal(faces.length/3,5970)
  const data=Buffer.from(P.buffer);let f=path.join(out,arm+'-pose-'+k+'.f64');fs.writeFileSync(f,data)
  if(k===0){const x=Buffer.from(Uint32Array.from(faces).buffer);fs.writeFileSync(path.join(out,arm+'-faces.u32'),x);}
  rows.push({pose:pose?{action:pose.action,key:pose.key,time:pose.time}:null,vertices:P.length/3,triangles:faces.length/3,positions_sha256:sha(data)})
 }
 report.candidates[arm]={sha256:sha(bytes),rows,faces_sha256:sha(fs.readFileSync(path.join(out,arm+'-faces.u32')))}
}
fs.writeFileSync(path.join(out,'native-readback.json'),JSON.stringify(report,null,2)+'\n');console.log('actual native readback',sha(fs.readFileSync(path.join(out,'native-readback.json'))));
