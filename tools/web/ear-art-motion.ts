/** Fixed physical auricle and pigment verification using ordinary GLTFLoader.
 * Preserve the prior actual head/body/hair pose arrays, compare directly
 * before reusing their large precise streams. No source geometry generation. */
import * as T from 'three';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {readFile,writeFile,mkdir} from 'node:fs/promises';import {createHash} from 'node:crypto';import {join} from 'node:path';
const [out,asset,baseline,baselineAsset]=process.argv.slice(2);
if(!out||!asset||!baseline||!baselineAsset)throw Error('Usage: ear-art-motion OUT ASSET.glb PRIOR_POSE_DIR PRIOR_ASSET.glb');
const sha=(x:Uint8Array|string)=>createHash('sha256').update(x).digest('hex'),raw=await readFile(asset),old=await readFile(baselineAsset);
const src=JSON.parse(await readFile(join(baseline,'pose-manifest.json'),'utf8'));
if(src.version!==1||src.assetSHA256!==sha(old)||!src.dense||src.poses.length!==10)throw Error('Expected exact ten prior pose files');
const gltf=await new GLTFLoader().parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength),'');
const map=new Map<string,T.SkinnedMesh>();gltf.scene.traverse(o=>{if(o instanceof T.SkinnedMesh){const n=o.name.replaceAll('_',' ');if(map.has(n))throw Error('Duplicate node '+n);map.set(n,o)}});
const ears=[-1,1].flatMap(s=>['Auricle','Inner ear helix','Inner ear cup'].map(n=>n+' '+s));
if(ears.some(n=>!map.has(n)))throw Error('Missing ear assembly');
const mixer=new T.AnimationMixer(gltf.scene),at=new T.Vector3();
function pose(name:string,t:number,weights?:Record<string,number>){
 mixer.stopAllAction();const clip=gltf.animations.find(c=>c.name===name);if(!clip)throw Error('Missing clip');mixer.clipAction(clip).reset().play();mixer.setTime(t);
 if(weights)for(const m of map.values())if(m.morphTargetDictionary)for(const [key,w] of Object.entries(weights))if(key in m.morphTargetDictionary)m.morphTargetInfluences![m.morphTargetDictionary[key]]=w;
 gltf.scene.updateMatrixWorld(true);for(const m of map.values())m.skeleton.update();
}
function pack(n:string){const m=map.get(n);if(!m)throw Error('Missing actual physical part '+n);return {name:n,positions:Array.from({length:m.geometry.attributes.position.count},(_,i)=>m.getVertexPosition(i,at).applyMatrix4(m.matrixWorld).toArray()).flat(),rest:Array.from(m.geometry.attributes.position.array),indices:Array.from(m.geometry.index!.array)}}
const equal=(a:number[],b:number[])=>a.length===b.length&&a.every((v,i)=>v===b[i]);
await mkdir(out,{recursive:true});const poses=[],expressions=[];
for(const row of src.poses){
 const bytes=await readFile(join(baseline,row.file));if(sha(bytes)!==row.sha256)throw Error('Stale prior pose');
 const ref=JSON.parse(bytes.toString('utf8'));if(ref.pose!==row.pose||ref.t!==row.time||ref.meshes.length!==31)throw Error('Wrong prior pose scope');
 pose(row.pose,row.time);
 for(const q of ref.meshes){const p=pack(q.name);if(!equal(p.positions,q.positions)||!equal(p.rest,q.rest)||!equal(p.indices,q.indices))throw Error('Unrelated physical geometry changed '+row.file+' '+q.name);}
 const record=JSON.stringify({pose:row.pose,t:row.time,meshes:ears.map(pack)});await writeFile(join(out,row.file),record);
 poses.push({...row,sha256:sha(record),priorSHA256:row.sha256,verifiedUnrelatedPoseMeshes:ref.meshes.length});
}
for(const [name,weights] of Object.entries({neutral:{Joy:0,Blink:0,ClosedSmile:0,CalmGaze:0},joy:{Joy:1,Blink:0,ClosedSmile:0,CalmGaze:0},blink:{Joy:0,Blink:1,ClosedSmile:0,CalmGaze:0},closedSmile:{Joy:0,Blink:0,ClosedSmile:1,CalmGaze:0},calmSmile:{Joy:0,Blink:0,ClosedSmile:1,CalmGaze:1}})){
 pose('standing',0,weights);const file='expression-'+name+'.json',record=JSON.stringify({name,weights,meshes:['Explicit low polygon head',...ears].map(pack)});
 await writeFile(join(out,file),record);expressions.push({file,name,weights,sha256:sha(record)});
}
await writeFile(join(out,'pose-manifest.json'),JSON.stringify({version:1,dense:true,assetSHA256:sha(raw),priorAssetSHA256:sha(old),poses,expressions},null,2)+'\n');
