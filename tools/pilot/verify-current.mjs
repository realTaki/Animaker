import {current} from '../../reference/pilot/current-profile.mjs';
export async function verifyBytes(buffer) {
 const raw=buffer instanceof ArrayBuffer?new Uint8Array(buffer):new Uint8Array(buffer.buffer,buffer.byteOffset,buffer.byteLength);
 if(raw.byteLength!==current.bytes)throw Error('Not the accepted Pilot GLB (length).');
 const sha=Array.from(new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256',raw)),x=>x.toString(16).padStart(2,'0')).join('');
 if(sha!==current.sha256)throw Error('Not the accepted Pilot GLB (SHA-256).');
 return {bytes:raw.byteLength,sha256:sha};
}
export function verifyLoaded(gltf){
 const meshes=[];gltf.scene.traverse(o=>{if(o.isMesh)meshes.push(o)});
 const face=gltf.scene.getObjectByName('Face'),head=gltf.scene.getObjectByName('Head'),hair=gltf.scene.getObjectByName('Hair'),eyes=meshes.filter(m=>m.userData.role==='Sclera and fixed iris'),lids=meshes.filter(m=>m.userData.role==='Upper eyelid skin');
 const tracks=gltf.animations.reduce((n,c)=>n+c.tracks.length,0);
 if(meshes.length!==current.meshes||gltf.animations.length!==current.clips||tracks!==current.channels||!head?.isBone||!face?.isSkinnedMesh||!face?.morphTargetDictionary||!('Lips_part' in face.morphTargetDictionary)||hair?.material?.map?.channel!==1||eyes.length!==2||lids.length!==2||eyes.some(o=>!o.material.map)||lids.some(o=>!('Blink' in o.morphTargetDictionary)))throw Error('Ordinary-loader Pilot feature check failed.');
 return {meshes:meshes.length,clips:gltf.animations.length,tracks,eyeMeshes:eyes.length,physicalLids:lids.length,portableHairUV:hair.material.map.channel};
}
