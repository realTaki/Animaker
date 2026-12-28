import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {join}from'node:path';
import assert from'node:assert/strict';
import{rawGLB,sha,json}from'./glb.mjs';
const cfg=JSON.parse(readFileSync(process.argv[2],'utf8')),source=rawGLB(process.argv[3]),fit=process.argv[4],out=process.argv[5],frozen=JSON.parse(readFileSync(join(fit,'freeze.json')));
assert.equal(frozen.source_sha256,source.sha256);mkdirSync(out,{recursive:false});
const clip=source.clip(cfg.clip),ci=clip.channels.map(c=>({id:clip.samplers[c.sampler].output,selected:/^hairstrand\d+_[0-3]$/.test(source.names[c.target.node])}));
const actualMeshes=source.doc.nodes.flatMap((n,i)=>n.mesh===undefined?[]:[{i,name:n.name,node:n,part:source.doc.meshes[n.mesh].primitives[0]}]);
const dynamic=new Set(frozen.subject_names),meta=[];let vstart=0,fstart=0;
let faceList=[],uvList=[],headOnlyList=[];
for(const {i,name,node,part:p} of actualMeshes){
 assert.equal(source.doc.meshes[node.mesh].primitives.length,1);
 const P=source.accessor(p.attributes.POSITION),F=source.accessor(p.indices),UV=p.attributes.TEXCOORD_0===undefined?null:source.accessor(p.attributes.TEXCOORD_0),w=source.accessor(p.attributes.WEIGHTS_0),jj=source.accessor(p.attributes.JOINTS_0),skin=source.doc.skins[node.skin];
 const V=P.length/3,nt=F.length/3,only=new Uint8Array(V);let affected=false;
 for(let k=0;k<V;k++){
  let sole=true;for(let j=0;j<4;j++)if(w[4*k+j]>0){
   const bn=source.names[skin.joints[jj[4*k+j]]];if(/^hairstrand\d+_[0-4]$/.test(bn))affected=true;if(bn!=='Head')sole=false;
  }only[k]=sole?1:0;
 }
 const kind=i>=352?(dynamic.has(name)?'dynamicSolid':/\b(?:ink|glint)\b/.test(name)?'hairInk':'otherHair'):(i>=322?'head':'apparel');
 assert(!dynamic.has(name)||affected);
 meta.push({id:i,name,kind,affected,V,T:nt,vstart,fstart,uv:UV!==null,head_only_count:only.reduce((s,v)=>s+v,0),index_sha256:sha(Buffer.from(F.buffer,F.byteOffset,F.byteLength))});
 faceList.push(Uint32Array.from(F));uvList.push(UV===null?new Float32Array(V*2):Float32Array.from(UV));headOnlyList.push(only);
 vstart+=V;fstart+=nt;
}
assert.equal(meta.length,215);assert.equal(meta.filter(x=>x.kind==='dynamicSolid').length,17);
function buffer(fn,arr){const b=Buffer.from(arr.buffer,arr.byteOffset,arr.byteLength);writeFileSync(join(out,fn),b);return sha(b);}
let allF=new Uint32Array(fstart*3),allUV=new Float32Array(vstart*2),allHead=new Uint8Array(vstart);
meta.forEach((m,i)=>{allF.set(faceList[i],m.fstart*3);allUV.set(uvList[i],m.vstart*2);allHead.set(headOnlyList[i],m.vstart);});
const metaFile={V:vstart,T:fstart,meshes:meta,F_sha256:buffer('indices.u32',allF),UV_sha256:buffer('uv.f32',allUV),headmask_sha256:buffer('headonly.u8',allHead)};
json(join(out,'mesh-contract.json'),metaFile);
console.log('actual complete geometry',vstart,fstart,'affected meshes',meta.filter(x=>x.affected).length);
const held=new Set([0,...cfg.held_frame_30hz,150]),rows=[];
for(const r of frozen.conditions){
 const assets={A:rawGLB(join(fit,r.id+'-A.glb')),B:rawGLB(join(fit,r.id+'-B.glb'))};
 assert.equal(assets.A.sha256,r.actual_A_sha256);assert.equal(assets.B.sha256,r.actual_B_sha256);
 for(const arm of ['A','B']){
  const g=assets[arm],restored=Buffer.from(g.raw);assert.equal(g.start,source.start);for(const {id}of ci)g.accessor(id,restored).set(source.accessor(id));assert.equal(sha(restored),source.sha256,'Non-clip bytes changed');
 }
 const restored=Buffer.from(assets.B.raw);for(const {id,selected}of ci)if(selected)assets.B.accessor(id,restored).set(assets.A.accessor(id));assert.equal(sha(restored),assets.A.sha256,'Other A/B bytes changed');
 for(const arm of ['A','B']){
  const g=assets[arm],t0=performance.now(),raw=g.raw;
  const obj=await new GLTFLoader().parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength),'');
  const nodeMap=new Map();obj.scene.traverse(o=>{if(o.isMesh){const a=obj.parser.associations.get(o);if(a?.nodes!==undefined)nodeMap.set(a.nodes,o);}});
  const models=meta.map(m=>{const model=nodeMap.get(m.id)??obj.scene.getObjectByName(T.PropertyBinding.sanitizeNodeName(m.name));assert(model?.isSkinnedMesh,'actual mesh missing '+m.name);assert.equal(model.geometry.attributes.position.count,m.V);assert.equal(model.geometry.index.count/3,m.T);const f=model.geometry.index.array;assert(f.every((x,i)=>x===allF[m.fstart*3+i]),'actual loader I mismatch');return model;});
  const expected= obj.animations.find(x=>x.name===cfg.clip);assert(expected);
  const H=obj.scene.getObjectByName('Head');assert(H?.isBone);
  const ch=Array.from({length:17},(_,c)=>Array.from({length:5},(_,j)=>obj.scene.getObjectByName('hairstrand'+c+'_'+j)));
  assert(ch.flat().every(x=>x?.isBone));
  const tips=meta.map((m,i)=>({m,model:models[i],i})).filter(x=>x.m.kind==='dynamicSolid').map(x=>{
   const uv=x.model.geometry.attributes.uv;let ids=[];for(let i=0;i<uv.count;i++)if(uv.getY(i)>1-1e-6)ids.push(i);assert(ids.length>0);return {...x,ids};
  });
  const mix=new T.AnimationMixer(obj.scene),act=mix.clipAction(expected);act.setLoop(T.LoopOnce,1);act.clampWhenFinished=true;act.play();
  const pos=new T.Vector3(),cent=new T.Vector3(),curr=new T.Vector3(),mx=new T.Matrix4(),p=new T.Vector3();
  let frames=[],traj=[],len0=null,maxlen=0;
  for(let k=0;k<=150;k++){
   mix.setTime(k/30);obj.scene.updateMatrixWorld(true);for(const s of models)s.skeleton.update();
   H.updateWorldMatrix(true,false);mx.copy(H.matrixWorld).invert();
   const tp=tips.map(({model,ids})=>{cent.set(0,0,0);for(const j of ids){model.getVertexPosition(j,pos);cent.add(pos.applyMatrix4(model.matrixWorld));}return cent.multiplyScalar(1/ids.length).applyMatrix4(mx).toArray()});
   const lengths=ch.flatMap(c=>c.slice(0,4).map((b,j)=>b.getWorldPosition(pos).distanceTo(c[j+1].getWorldPosition(curr))));
   if(!len0)len0=lengths;maxlen=Math.max(maxlen,...lengths.map((x,i)=>Math.abs(x-len0[i])));
   traj.push({k,tips:tp,lengths});
   if(held.has(k)){
    const P=new Float64Array(vstart*3);for(let i=0;i<models.length;i++){const model=models[i],m=meta[i];for(let j=0;j<m.V;j++){model.getVertexPosition(j,pos);pos.applyMatrix4(model.matrixWorld).toArray(P,3*(m.vstart+j));}}
    const file=r.id+'-'+arm+'-f'+String(k).padStart(3,'0')+'.f64';frames.push({k,file,sha256:buffer(file,P)});
   }
  }
  const f=r.id+'-'+arm+'-trajectory.json';json(join(out,f),{tip_names:tips.map(x=>x.m.name),frames:traj,max_internal_length_drift_m:maxlen});
  const rec={id:r.id,wind:r.wind,arm,asset_sha256:g.sha256,matched_complete_meshes:models.length,geometry_material_and_other_clip_bytes_exact:true,only_selected_A_B_bytes_changed:true,frames,trajectory_file:f,trajectory_sha256:sha(readFileSync(join(out,f))),seconds:(performance.now()-t0)/1000};
  rows.push(rec);console.log('ordinary loaded',r.id,arm,'poses',frames.length,'time',rec.seconds);
 }
}
json(join(out,'readback.json'),{source_sha256:source.sha256,candidate_freeze_sha256:sha(readFileSync(join(fit,'freeze.json'))),mesh_contract_sha256:sha(readFileSync(join(out,'mesh-contract.json'))),rows});
