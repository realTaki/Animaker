import fs from 'node:fs';import crypto from 'node:crypto';import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
globalThis.self=globalThis;
globalThis.createImageBitmap=async()=>({width:1,height:1,close(){}}); // actual native geometry/skin parser only; no source texture rendering
if (!globalThis.ProgressEvent) globalThis.ProgressEvent=class{constructor(type,p){this.type=type;Object.assign(this,p)}};
const sha=x=>crypto.createHash('sha256').update(x).digest('hex'),rr={};
for(const arm of ['A','B']){
 const bytes=fs.readFileSync(`candidate-private/${arm}-native.glb`),ab=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
 const g=await new Promise((ok,err)=>new GLTFLoader().parse(ab,'',ok,err));let mesh=[];
 g.scene.traverse(o=>{if(o.isMesh){const a=g.parser.associations.get(o);mesh.push({o,a})}});
 const hits=mesh.filter(({a})=>a&&a.primitives===1&&a.meshes===0);const p=hits[0]?.o;
 if(hits.length!==1||!p)throw new Error('native hair primitive ambiguous');
 const z=p.geometry,attrs=Object.keys(z.attributes);if(z.index.count/3!==8001||z.attributes.position.count!==5881||!p.isSkinnedMesh||p.skeleton.bones.length!==107||p.morphTargetInfluences.length!==23)throw new Error('actual hair native readback invalid');
 const hashes={};for(const [k,v]of Object.entries(z.attributes)){if(!v.array.every(Number.isFinite))throw Error('nonfinite attr '+k);hashes[k]=sha(Buffer.from(v.array.buffer,v.array.byteOffset,v.array.byteLength))}
 rr[arm]={source_native_glb_sha256:sha(bytes),meshes:mesh.length,hair_actual_T:z.index.count/3,hair_actual_V:z.attributes.position.count,skin_bones:p.skeleton.bones.length,morph_targets:p.morphTargetInfluences.length,actual_attr_hashes:hashes,attrs,geometry_only_dummy_texture_decode:true};
}
fs.writeFileSync('stock-node-receipt.json',JSON.stringify(rr,null,2));console.log(JSON.stringify(rr));
