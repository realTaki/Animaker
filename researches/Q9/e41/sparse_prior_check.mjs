import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';import {REVISION} from 'three';
const cfg=window.CFG,b=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer;
const sha=async arr=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',arr.buffer.slice(arr.byteOffset,arr.byteOffset+arr.byteLength))),x=>x.toString(16).padStart(2,'0')).join('');
(async()=>{const g=await new Promise((r,j)=>new GLTFLoader().parse(b(cfg.asset),'',r,j));let mesh=null;g.scene.traverse(o=>{if(o.isMesh&&g.parser.associations.get(o)?.meshes===cfg.mesh)mesh=o});if(!mesh)throw Error('missing actual native sparse carrier');
let out={three:REVISION,actualMorphBuffers:[],morphRelative:mesh.geometry.morphTargetsRelative,actualNativeRows:mesh.geometry.attributes.position.count}
for(const [name,expected]of Object.entries(cfg.expected)){
 const m=mesh.geometry.morphAttributes[name];if(!m||m.length!==expected.length)throw Error('actual native target roster wrong '+name);
 for(let i=0;i<m.length;i++){let z=m[i];out.actualMorphBuffers.push({attribute:name,target:i,rows:z.count,componentType:z.array.constructor.name,sha256:await sha(z.array),matches:(await sha(z.array))===expected[i]});}
}
window.RECEIPT=out;document.title='READY'
})().catch(e=>{window.ERROR=String(e.stack||e);document.title='FAILED'})
