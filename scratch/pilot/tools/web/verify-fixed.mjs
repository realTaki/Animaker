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
const lower=find("Lower_eyelid_skin");
if(lower.length){assert.equal(lower.length,2);for(const lid of lower){
 assert(lid.material.isMeshStandardMaterial&&lid.geometry.hasAttribute('color'));
 assert.deepEqual(Object.keys(lid.morphTargetDictionary),['Blink_1_3','Blink_2_3','Blink']);
 assert.equal(lid.geometry.morphAttributes.normal.length,3);
 const g=lid.geometry,p=g.getAttribute('position'),last=g.morphAttributes.position[2];
 let up=0;for(let i=0;i<p.count;i++)up=Math.max(up,last.getY(i)-(g.morphTargetsRelative?0:p.getY(i)));
 assert(up>.002,'A named lower lid must actually move upwards to the closing seam.');
}}
assert.deepEqual(new Set(eyes.map(x=>x.parent.userData.side)),new Set(['L','R']));
console.log(JSON.stringify({opticShells:eyes.length,independentBrows:brows.length,nose:nose.length,continuousMouth:mouth.length,mobileLids:lids.length,rigidBlinkLashes:lashes.length,clips:animations.length,interocularDeltaZ:distance,glbBytes:r.length}));
// Check topology in the portable asset, not in its authoring JSON. A removed
// triangle counter alone is not evidence of a welded opening.
const raw=JSON.parse(r.subarray(20,20+r.readUInt32LE(12)).toString('utf8'));
const faceNode=raw.nodes.find(n=>n.name==='Face'),prim=raw.meshes[faceNode.mesh].primitives[0];
const openings=prim.extras?.anatomicalOpenings??[],fg=scene.getObjectByName('Face')?.geometry;
for(const opening of openings){const idx=fg.index,pos=fg.getAttribute('position'),count=new Map(),director=new Map();
 const k=(x,y)=>Math.min(x,y)+':'+Math.max(x,y);
 for(let i=0;i<idx.count;i+=3)for(let j=0;j<3;j++){const x=idx.getX(i+j),y=idx.getX(i+(j+1)%3);const id=k(x,y);count.set(id,(count.get(id)??0)+1);director.set(id,(director.get(id)??0)+(x<y?1:-1));}
 assert(opening.removedTriangles>0);assert(opening.rings.length>=3);const N=opening.rings[0].length;
 for(const ring of opening.rings){assert.equal(ring.length,N);for(let j=0;j<N;j++){const e=k(ring[j],ring[(j+1)%N]);assert.equal(count.get(e),2,'Rim and actual skin must share two incident faces');assert.equal(director.get(e),0,'Rim and skin winding must oppose');}}
 for(let j=0;j<N;j++)for(let s=1;s<opening.rings.length;s++){const e=k(opening.rings[s-1][j],opening.rings[s][j]);assert.equal(count.get(e),2,'Wall must be continuous');assert.equal(director.get(e),0);}
 const center=opening.floor;assert(Number.isFinite(pos.getZ(center)));const zavg=opening.rings.map(r=>r.reduce((a,i)=>a+pos.getZ(i)/r.length,0));
 assert(zavg[0]-zavg.at(-1)>.001,'Socket must have measurable physical wall/floor depth');
 console.log(opening.name,N+' welded boundary vertices, '+(opening.rings.length-1)+' wall rings, depth '+((zavg[0]-zavg.at(-1))*1000).toFixed(2)+'mm');
}
if(openings.length)assert(openings.some(r=>r.name==='Orbit.L')&&openings.some(r=>r.name==='Orbit.R'));
