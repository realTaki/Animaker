import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {makeBust} from '../../reference/manju/model.mjs';
import {separateIndexedSurface,geometryFromVertices} from '../../base/neutral-study/indexed-surface.mjs';
// Browser FileReader used for GLTF binary assembly (no remote services).
globalThis.FileReader=class{
 readAsArrayBuffer(blob){blob.arrayBuffer().then(x=>{this.result=x;this.onloadend?.()},e=>this.onerror?.(e))}
 readAsDataURL(blob){blob.arrayBuffer().then(x=>{this.result='data:'+blob.type+';base64,'+Buffer.from(x).toString('base64');this.onloadend?.()},e=>this.onerror?.(e))}
};
const out=process.argv[2],connected=process.argv.includes('--connected');if(!out)throw new Error('Usage: export-sculpt-asset.mjs OUTPUT_DIRECTORY');await mkdir(out,{recursive:true});
const hash=x=>createHash('sha256').update(x).digest('hex');
const mesh={};let topology,topoHash;
for(const shape of ['seed','sculpt']){
 const root=makeBust({shape,hair:false,clothes:false,connected}),obj=root.children.find(o=>o.name==='head');
 const data=separateIndexedSurface(obj),key=hash(JSON.stringify(data.topology));
 if(!topology){topology=data.topology;topoHash=key;await writeFile(join(out,'head-topology.json'),JSON.stringify(topology));}
 else assert.equal(key,topoHash,'Same editable topology across two character geometries');
 const pos=new Float32Array(data.positions);await writeFile(join(out,shape+'-head-positions.f32'),Buffer.from(pos.buffer));
 const fresh=geometryFromVertices(topology,Array.from(pos));
 assert.deepEqual(fresh.attributes.position.array,obj.geometry.attributes.position.array);
 // Replace actual surface by its explicit indexed data for a real, standalone asset.
 if(obj.geometry.attributes.color)fresh.setAttribute('color',obj.geometry.attributes.color.clone());
 obj.geometry.dispose();obj.geometry=fresh;
 const scene=new T.Scene();scene.add(root);
 const buf=await new GLTFExporter().parseAsync(scene,{binary:true,onlyVisible:true});
 const raw=Buffer.from(buf);await writeFile(join(out,shape+'-head.glb'),raw);
 globalThis.self=globalThis;let imported;
 const asset=await new GLTFLoader().parseAsync(buf,'');asset.scene.traverse(o=>{if(o.name==='head')imported=o});
 assert(imported);assert.deepEqual(imported.geometry.attributes.position.array,pos);
 mesh[shape]={vertexCount:topology.vertexCount,triangles:topology.indices.length/3,positionHash:hash(Buffer.from(pos.buffer)),glbHash:hash(raw),bytes:raw.length};
}
assert.notEqual(mesh.seed.positionHash,mesh.sculpt.positionHash);
await writeFile(join(out,'manifest.json'),JSON.stringify({topologyVersion:connected?'connected-head-neck-v2':'head-only-v1',units:'chin-to-crown length',axes:'Y up, positive Z front, X left/right',topologyHash:topoHash,storage:'little-endian float32 xyz vertex slots',mesh},null,2));
console.log(mesh);
