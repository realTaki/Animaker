import * as T from 'three';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const raw=await readFile(process.argv[2]??'dist/willow/willow-wardrobe.glb'),g=await new GLTFLoader().parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength),'');
const meshes:T.SkinnedMesh[]=[];g.scene.traverse(o=>{if(o instanceof T.SkinnedMesh)meshes.push(o)});const targets=meshes.filter(m=>m.morphTargetDictionary&&'GazeUp'in m.morphTargetDictionary);assert.equal(targets.length,10);assert.equal(g.animations.length,13);
const mix=new T.AnimationMixer(g.scene),seek=(n:string,t:number)=>{mix.stopAllAction();const a=g.animations.find(c=>c.name===n);assert(a);mix.clipAction(a).reset().play();mix.setTime(t);g.scene.updateMatrixWorld(true);for(const m of meshes)m.skeleton.update();}
const active=(m:T.SkinnedMesh,n:string)=>m.morphTargetInfluences![m.morphTargetDictionary[n]];
function arrays(){return new Map(meshes.map(m=>[m.name,Float32Array.from(Array.from({length:m.geometry.attributes.position.count},(_,i)=>m.getVertexPosition(i,new T.Vector3()).applyMatrix4(m.matrixWorld).toArray()).flat())]));}
seek('Upward gaze',0);assert(targets.every(m=>active(m,'GazeUp')===0));const A=arrays();
seek('Upward gaze',1.5);assert(targets.every(m=>active(m,'GazeUp')===1));const B=arrays(),changed=[],movement=[];
for(const [n,a]of A){const b=B.get(n)!;if(!Buffer.from(a.buffer).equals(Buffer.from(b.buffer))){changed.push(n);let min=Infinity,max=0;for(let i=0;i<a.length;i+=3){const d=Math.hypot(a[i]-b[i],a[i+1]-b[i+1],a[i+2]-b[i+2]);min=Math.min(min,d);max=Math.max(max,d);}movement.push({name:n,minM:min,maxM:max});}}
assert.deepEqual(changed.sort(),targets.map(m=>m.name).sort());assert(movement.every(m=>m.minM>.006));
for(const clip of g.animations.filter(c=>c.name!=='Upward gaze')){seek(clip.name,Math.min(1.5,clip.duration*.55));assert(targets.every(m=>active(m,'GazeUp')===0),clip.name);}
console.log(JSON.stringify({ordinaryActualMeshes:meshes.length,clips:g.animations.length,movedMeshes:changed,actualMovement:movement,allOldClipsGazeZero:true},null,2));
