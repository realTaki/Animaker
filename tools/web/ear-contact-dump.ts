/** Ordinary GLTFLoader evaluates the actual ear and responsible hair surfaces
 * in the same ten articulated cloth/pose samples. No procedural generation. */
import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {readFile,writeFile,mkdir} from 'node:fs/promises';import {createHash} from 'node:crypto';
const [out,asset]=process.argv.slice(2);if(!out||!asset)throw Error('usage: ear-contact-dump OUT ACTUAL.glb');
const raw=await readFile(asset),g=await new GLTFLoader().parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength),'');
const meshes:T.SkinnedMesh[]=[];g.scene.traverse(m=>{if(m instanceof T.SkinnedMesh)meshes.push(m)});
const parts=meshes.filter(m=>/^(Auricle|Inner_ear_helix|Inner_ear_cup)_-1$|^Front_drape_lock_-1_(solid|parting_ink|strand_ink)$/.test(m.name));if(parts.length!==6)throw Error('Missing actual ear or responsible drape');
const fileSHA=(data:Uint8Array|string)=>createHash('sha256').update(data).digest('hex'),receipt={assetSHA256:fileSHA(raw),version:1,dense:true,poses:[] as {pose:string;time:number;file:string;sha256:string}[]};
const mix=new T.AnimationMixer(g.scene),v=new T.Vector3();await mkdir(out,{recursive:true});
for(const [pose,t]of [['standing',0],['greet',0],['offer',0],...([.65,.85,1.2,1.6,2.1,2.8,4.8].map(t=>['Cloth turn and rest',t]))]as [string,number][]){
 mix.stopAllAction();const clip=g.animations.find(a=>a.name===pose);if(!clip)throw Error('Missing actual clip');mix.clipAction(clip).reset().play();mix.setTime(t);g.scene.updateMatrixWorld(true);for(const m of meshes)m.skeleton.update();
 const packed=parts.map(m=>({name:m.name.replaceAll('_',' '),positions:Array.from({length:m.geometry.attributes.position.count},(_,i)=>m.getVertexPosition(i,v).applyMatrix4(m.matrixWorld).toArray()).flat(),rest:Array.from(m.geometry.attributes.position.array),indices:Array.from(m.geometry.index!.array)}));
 const file=pose.replaceAll(' ','-')+(t?'-'+t.toFixed(2):'')+'.json',data=JSON.stringify({pose,t,meshes:packed});await writeFile(out+'/'+file,data);receipt.poses.push({file,pose,time:t,sha256:fileSHA(data)});
}
await writeFile(out+'/pose-manifest.json',JSON.stringify(receipt,null,2)+'\n');
