/** Review the actual portable GLB, not procedural endpoint inputs. */
import * as T from 'three';
import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const out=process.argv[2];if(!out)throw Error('Private artifact destination required');
await mkdir(out,{recursive:true});
const b=await readFile('dist/willow-wardrobe.glb'),a=await new GLTFLoader().parseAsync(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),'');
const allTargets:T.SkinnedMesh[]=[];a.scene.traverse(o=>{if(o instanceof T.SkinnedMesh&&o.morphTargetDictionary&&'Joy' in o.morphTargetDictionary)allTargets.push(o)});
const meshes=allTargets.filter(m=>m.name!=='Fixed_mandibular_ink');assert.equal(allTargets.length,5);
assert.equal(meshes.length,4);assert(meshes.every(m=>m.geometry.morphAttributes.position?.length===(m.name==='Explicit_low_polygon_head'?3:2)&&m.geometry.morphAttributes.normal?.length===(m.name==='Explicit_low_polygon_head'?3:2)));
const mix=new T.AnimationMixer(a.scene),clip=a.animations.find(c=>c.name==='Joyful smile')!;assert(clip);
const action=mix.clipAction(clip).reset().play();mix.setTime(1.5);assert(allTargets.every(m=>Math.abs(m.morphTargetInfluences![m.morphTargetDictionary!.Joy]-1)<1e-6),'Actual animation clip did not open all cavities');
mix.stopAllAction();mix.clipAction(a.animations.find(c=>c.name==='standing')!).reset().play();mix.setTime(0);a.scene.updateMatrixWorld(true);
const q=new T.Vector3();
for(let k=0;k<=8;k++){
 const weight=k/8,desc=[];
 for(const m of meshes){
  m.morphTargetInfluences![m.morphTargetDictionary!.Joy]=weight;m.skeleton.update();
  const points=[];for(let i=0;i<m.geometry.attributes.position.count;i++){m.getVertexPosition(i,q);q.applyMatrix4(m.matrixWorld);assert(Number.isFinite(q.lengthSq()));points.push(...q.toArray())}
  desc.push({name:m.name,positions:points,indices:Array.from(m.geometry.index!.array)});
 }
 await writeFile(out+'/joy-'+k+'.json',JSON.stringify({weight,meshes:desc}));
}
console.log({actualImportedMorphMeshes:meshes.map(m=>m.name),sameClipTargetCount:clip.tracks.length,poses:9});
// Evaluate actual simultaneous exported skeletal motion plus the physical
// facial endpoint, rather than merely preserving an unposed mesh.
const hair:T.SkinnedMesh[]=[];a.scene.traverse(o=>{if(o instanceof T.SkinnedMesh&&(o.name.endsWith('_solid')||o.name==='Cream_crown'||o.name==='Inner_scalp_curtain'))hair.push(o);});
assert.equal(hair.length,20);
for(const [name,time] of [['greet',0],['Cloth turn and rest',.85],['Cloth turn and rest',1.2]] as const){
 mix.stopAllAction();mix.clipAction(a.animations.find(c=>c.name===name)!).reset().play();mix.setTime(time);
 for(const m of meshes)m.morphTargetInfluences![m.morphTargetDictionary!.Joy]=1;
 a.scene.updateMatrixWorld(true);
 const parts=[...meshes,...hair].map(m=>{
  m.skeleton.update();const rest=m.geometry.attributes.position,positions=[];
  for(let i=0;i<rest.count;i++){m.getVertexPosition(i,q);q.applyMatrix4(m.matrixWorld);positions.push(...q.toArray())}
  return {name:m.name,rest:Array.from(rest.array),positions,indices:Array.from(m.geometry.index!.array),hair:hair.includes(m)};
 });
 await writeFile(out+'/coupled-'+name.replaceAll(' ','-')+'-'+time+'.json',JSON.stringify({pose:name,time,parts}));
}
