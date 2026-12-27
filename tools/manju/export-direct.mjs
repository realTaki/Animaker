import * as T from 'three';import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {mkdir,writeFile} from 'node:fs/promises';import {join} from 'node:path';import {createHash} from 'node:crypto';import assert from 'node:assert/strict';
import {makeExplicitBust} from '../../reference/manju/direct-mesh.mjs';
globalThis.self=globalThis;
globalThis.FileReader=class{
 readAsArrayBuffer(blob){blob.arrayBuffer().then(x=>{this.result=x;this.onloadend?.()},e=>this.onerror?.(e))}
 readAsDataURL(blob){blob.arrayBuffer().then(x=>{this.result='data:'+blob.type+';base64,'+Buffer.from(x).toString('base64');this.onloadend?.()},e=>this.onerror?.(e))}
};
const out=process.argv[2];if(!out)throw Error('Usage: export-direct.mjs OUTPUT_DIRECTORY');await mkdir(out,{recursive:true});const report={};
const hash=a=>createHash('sha256').update(Buffer.from(a.buffer,a.byteOffset,a.byteLength)).digest('hex');
for(const kind of ['seed','sculpt','relaxed','dense']){
 const root=makeExplicitBust(kind,{clothes:false}),head=root.children.find(o=>o.name==='head'),p=head.geometry.attributes.position.array,ix=head.geometry.index.array;
 const scene=new T.Scene();scene.add(root);const glb=await new GLTFExporter().parseAsync(scene,{binary:true,onlyVisible:true});
 let back;const loaded=await new GLTFLoader().parseAsync(glb,'');loaded.scene.traverse(o=>{if(o.name==='head')back=o});assert(back);assert.deepEqual(back.geometry.attributes.position.array,p);assert.deepEqual(back.geometry.index.array,ix);
 await writeFile(join(out,kind+'-connected.glb'),Buffer.from(glb));await writeFile(join(out,kind+'-vertices.f32'),Buffer.from(p.buffer,p.byteOffset,p.byteLength));
 let obj=['# Animaker explicit refined connected head-neck, positive Z front, positive Y up'];
 for(let j=0;j<p.length;j+=3)obj.push('v '+p.slice(j,j+3).join(' '));for(let j=0;j<ix.length;j+=3)obj.push('f '+Array.from(ix.slice(j,j+3),v=>v+1).join(' '));
 await writeFile(join(out,kind+'-skin.obj'),obj.join('\n')+'\n');
 report[kind]={vertices:p.length/3,triangles:ix.length/3,positions:hash(p),topology:hash(ix),glb_bytes:glb.byteLength};
}
assert.notEqual(report.seed.positions,report.sculpt.positions);assert.equal(report.seed.topology,report.sculpt.topology);await writeFile(join(out,'manifest.json'),JSON.stringify(report,null,2));console.log(report)
