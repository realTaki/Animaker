import fs from 'node:fs';import {createHash}from 'node:crypto';import path from 'node:path';import {pathToFileURL}from 'node:url';
const [root,glb,out]=process.argv.slice(2);
const THREE=await import(pathToFileURL(path.join(root,'node_modules/three/build/three.module.js')));
const {GLTFLoader}=await import(pathToFileURL(path.join(root,'node_modules/three/examples/jsm/loaders/GLTFLoader.js')));
const r=fs.readFileSync(glb);const buf=r.buffer.slice(r.byteOffset,r.byteOffset+r.byteLength);const g=await new Promise((ok,bad)=>new GLTFLoader().parse(buf,'',ok,bad));
const objects=[];g.scene.traverse(o=>{if(o.isSkinnedMesh)objects.push(o)});g.scene.updateMatrixWorld(true);
const v=new THREE.Vector3();const rest=objects.map(m=>{m.skeleton.update();const a=[];for(let j=0;j<m.geometry.attributes.position.count;j++){m.getVertexPosition(j,v);v.applyMatrix4(m.matrixWorld);a.push(...v.toArray())}return a});
const mx=rest.map((a,j)=>Math.max(...a.map((x,k)=>Math.abs(x-objects[j].geometry.attributes.position.array[k]))));
const report={glbSHA:createHash('sha256').update(r).digest('hex'),nativeSkinnedMeshes:objects.length,actualJoints:objects[0].skeleton.bones.length,restPositionMaxError:Math.max(...mx),clips:[],posedArrays:[]};
for(const clip of g.animations){
 const mix=new THREE.AnimationMixer(g.scene);const action=mix.clipAction(clip);action.setLoop(THREE.LoopOnce,1);action.clampWhenFinished=true;action.play();let samples=[];
 for(const t of [0,.25,.5,.75,1].map(x=>x*clip.duration)){
  mix.setTime(t);g.scene.updateMatrixWorld(true);let max=0,moved=0,sum=0,n=0,part=[];
  objects.forEach((m,j)=>{m.skeleton.update();let a=0,b=0;for(let k=0;k<m.geometry.attributes.position.count;k++){m.getVertexPosition(k,v).applyMatrix4(m.matrixWorld);let d=Math.hypot(v.x-rest[j][3*k],v.y-rest[j][3*k+1],v.z-rest[j][3*k+2]);max=Math.max(max,d);a=Math.max(a,d);sum+=d;n++;if(d>1e-6)moved++;if(d>1e-6)b++}part.push({name:m.name,max:a,moved:b})});samples.push({t,totalV:n,moved,maxShift_m:max,meanShift_m:sum/n,topMoved:part.sort((a,b)=>b.max-a.max).slice(0,5)});
  if (t===clip.duration*.25||t===clip.duration*.75){let pp=[];objects.forEach((m,j)=>{let a=[];for(let k=0;k<m.geometry.attributes.position.count;k++){m.getVertexPosition(k,v).applyMatrix4(m.matrixWorld);a.push(...v.toArray())}pp.push({name:m.name,P:a})});report.posedArrays.push({clip:clip.name,t,meshPositions:pp})}
 }
 mix.stopAllAction();mix.uncacheRoot(g.scene);report.clips.push({name:clip.name,duration:clip.duration,tracks:clip.tracks.length,samples});
}
fs.writeFileSync(out,JSON.stringify(report));console.log(JSON.stringify({...report,posedArrays:report.posedArrays.map(p=>({clip:p.clip,t:p.t,meshes:p.meshPositions.length}))},null,2));
