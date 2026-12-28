/* Independent existing Three.js GLTFLoader and AnimationMixer in Node.
Embedded texture decoding unavailable in Node; texture placeholders only,
geometry/skin/morph/animation nodes and samplers from actual GLB unchanged.
No visual render claims. */
import fs from 'node:fs/promises';
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
globalThis.self=globalThis;
const rows=[];
for(const file of ['A-native.glb','B-compat.glb']){
 const raw=await fs.readFile(file);const loader=new GLTFLoader();
 loader.register(()=>({name:'Q9E5_GEOMETRY_ONLY_NODE_TEXTURE_PLACEHOLDER',loadTexture:()=>Promise.resolve(new THREE.Texture())}));
 const obj=await loader.parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength),'');
 const scene=obj.scene,mixer=new THREE.AnimationMixer(scene);const parts=[];
 scene.traverse(o=>{if(o.isMesh)parts.push(o)});
 const clips=[null,'Idle_Look','Walk_Loop','Jump_Land','Q9e5_BlinkJaw'];
 const dt={'Idle_Look':3.799999952316284,'Walk_Loop':.9300000071525574,'Jump_Land':1.2666670083999634,'Q9e5_BlinkJaw':1};
 for(const clip of clips){
  const ac=clip?obj.animations.find(a=>a.name===clip):null;
  if(clip&&!ac){rows.push({file,missingClip:clip});continue}
  for(const q of clip?[0,.125,.25,.375,.5,.625,.75,.875,1]:[0]){
   const t=clip?q*dt[clip]:0;mixer.stopAllAction();mixer.setTime(0);
   if(ac){const act=mixer.clipAction(ac);act.reset().setLoop(THREE.LoopOnce,1);act.clampWhenFinished=true;act.play();mixer.setTime(t)}
   scene.updateMatrixWorld(true);scene.traverse(o=>{if(o.isSkinnedMesh)o.skeleton.update()});
   const d={};
   for(const o of parts){
    const n=o.geometry.attributes.position.count;
    const idx=[0,Math.floor(n/2),n-1];d[o.name]={indices:idx,points:idx.map(i=>o.getVertexPosition(i,new THREE.Vector3()).applyMatrix4(o.matrixWorld).toArray()),weights:o.morphTargetInfluences??null,vertexCount:n};
   }
   rows.push({file,clip,sourceSeconds:t,sourceFraction:q,parts:d});console.log(file,clip,q);
  }
 }
}
await fs.writeFile('actual-mixer-readback.json',JSON.stringify({threeRevision:THREE.REVISION,scope:'actual native GLTFLoader parsed geometry, no browser or texture rendering; exact clips sampled by ordinary AnimationMixer',rows},null,2)+'\n');
