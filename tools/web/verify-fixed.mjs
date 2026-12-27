import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {Vector3} from "three";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
// Independent glTF 2.0 load. Do not import Pilot's renderer, shader modules,
// character authoring code, atlas data, or any reference imagery.
const file=process.argv[2]??"dist/anime-pilot-fixed.glb",r=await readFile(file),b=r.buffer.slice(r.byteOffset,r.byteOffset+r.byteLength);
const {scene,animations}=await new GLTFLoader().parseAsync(b,"");
const find=prefix=>{const out=[];scene.traverse(o=>{if(o.isMesh&&o.name.startsWith(prefix))out.push(o);});return out;};
const eyes=find("Sclera_and_fixed_iris"),lashes=find("Physical_tapered_upper_lash"),lids=find("Upper_eyelid_skin"),brows=find("Neutral_brow"),nose=find("Neutral_nose"),mouth=find("Continuous_neutral_mouth");
assert.deepEqual([eyes.length,lashes.length,lids.length,brows.length,nose.length,mouth.length],[2,2,2,2,1,1]);assert(animations.length>=29);
const head=scene.getObjectByName("Head");assert(head?.isBone);
const locate=m=>{const g=m.geometry,uv=g.getAttribute("uv");let best=Infinity,idx=0;for(let i=0;i<uv.count;i++){const d=uv.getX(i)**2+uv.getY(i)**2;if(d<best){best=d;idx=i;}}
return m.localToWorld(new Vector3().fromBufferAttribute(g.getAttribute("position"),idx));};
scene.updateMatrixWorld(true);const start=eyes.map(locate);assert(start[0].distanceTo(start[1])>.04);
const distance=[];const q0=head.quaternion.clone();
for(const yaw of [-45,45]){head.quaternion.copy(q0);head.rotateY(yaw*Math.PI/180);scene.updateMatrixWorld(true);const next=eyes.map(locate);assert(Math.abs(start[0].distanceTo(start[1])-next[0].distanceTo(next[1]))<1e-5);distance.push(next[0].z-next[1].z);}
assert(distance[0]*distance[1]<0,"real near/far positions did not reverse under the rig");
for(const m of [...lids,...lashes]){assert.deepEqual(Object.keys(m.morphTargetDictionary),["Blink_1_3","Blink_2_3","Blink"]);for(const a of m.geometry.morphAttributes.position)assert(a.array.every(Number.isFinite));}
for(const m of eyes){assert(m.geometry.getAttribute("color"));assert(!m.material.isShaderMaterial);}
for(const lid of lids){assert(lid.material.isMeshStandardMaterial,"skin cap must share the lit face material");assert(lid.geometry.hasAttribute("color"));assert.deepEqual(lid.geometry.morphAttributes.normal.length,3);assert(lid.parent.userData.side===lid.userData.side);
 const g=lid.geometry,start=g.getAttribute("position"),delta=g.morphAttributes.position[2],idx=g.index;
 const xy=(i,k)=>delta.getComponent(i,k)+(g.morphTargetsRelative?start.getComponent(i,k):0);
 let forward=0,backward=0;for(let k=0;k<idx.count;k+=3){const a=idx.getX(k),b=idx.getX(k+1),c=idx.getX(k+2),w=(xy(b,0)-xy(a,0))*(xy(c,1)-xy(a,1))-(xy(b,1)-xy(a,1))*(xy(c,0)-xy(a,0));if(w>1e-11)forward++;if(w< -1e-11)backward++;}
 assert(forward>idx.count*.28&&backward===0,"Both *mirrored* closed eyelid surfaces must face outward under lit single-sided PBR");
}
assert.deepEqual(new Set(eyes.map(x=>x.parent.userData.side)),new Set(['L','R']));
console.log(JSON.stringify({opticShells:eyes.length,independentBrows:brows.length,nose:nose.length,continuousMouth:mouth.length,mobileLids:lids.length,rigidBlinkLashes:lashes.length,clips:animations.length,interocularDeltaZ:distance,glbBytes:r.length}));
