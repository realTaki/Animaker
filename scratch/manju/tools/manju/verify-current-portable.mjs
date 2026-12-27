import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {geometryReceipt,verifyGeometryReceipt} from '../../../../base/qa/geometry-receipt.mjs';
import {MANJU_CURRENT_PROFILE as profile} from '../../current-profile.mjs';
export async function sha256(bytes){const result=new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256',bytes));return [...result].map(v=>v.toString(16).padStart(2,'0')).join('')}
// Actual ordinary GLB only. No role geometry generator or source video enters
// this verification path, in Node or browser.
export async function readVerifiedCurrent(bytes){
 const array=bytes instanceof ArrayBuffer?bytes:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),digest=await sha256(array);
 const identities=[{bytes:profile.expectedAssetBytes,sha256:profile.expectedAssetSHA256},...profile.approvedAssetVariants];
 if(!identities.some(q=>q.bytes===array.byteLength&&q.sha256===digest))throw Error('Not the verified current Manju ordinary GLB (size or SHA-256 mismatch)');
 const gltf=await new GLTFLoader().parseAsync(array,'');let head,physical=new Map(),targetMeshes=0,totalMeshes=0;gltf.scene.traverse(o=>{if(!o.isMesh)return;totalMeshes++;if(o.name===profile.headNode)head=o;if(/^hair_\d\d_/.test(o.name)){const i=Number(o.name.split('_')[1]);if(physical.has(i))throw Error('Duplicate ordinary hair ordinal');physical.set(i,o)}if(o.morphTargetDictionary){targetMeshes++;const targetNames=Object.keys(o.morphTargetDictionary).sort();if(targetNames.join('|')!==profile.expectedTargetLabels.slice().sort().join('|'))throw Error('Unexpected real shape target labels')}});
 if(!head||physical.size!==profile.actualPhysicalHairCount||profile.physicalNames.length!==physical.size||targetMeshes!==profile.expectedTargetMeshes)throw Error('Unexpected actual current geometry inventory');
 const records=[{name:'HEAD',mesh:head},...profile.physicalNames.map((name,i)=>({name,mesh:physical.get(i)}))];const receipt=await geometryReceipt(records.map(({name,mesh})=>{if(!mesh?.geometry.index)throw Error('Missing actual indexed physical mesh '+name);return {name,positions:mesh.geometry.attributes.position.array,indices:mesh.geometry.index.array}}));verifyGeometryReceipt(profile.expectedGeometry,receipt);
 const clips=gltf.animations.map(c=>({name:c.name,tracks:c.tracks.length}));if(clips.map(c=>c.name).join('|')!==profile.expectedClips.join('|')||clips.some(c=>c.tracks!==profile.expectedTargetMeshes))throw Error('Unexpected ordinary animation clips/tracks');
 return {gltf,receipt:{profile:profile.id,assetSHA256:digest,bytes:array.byteLength,physicalGeometry:receipt,physicalHair:physical.size,targetMeshes,totalMeshes,clips}};
}
