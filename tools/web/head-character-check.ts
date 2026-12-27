import * as T from 'three';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import topology from '../../scratch/willow/profile/head-expression-cage.json';
const vertices=topology.neutral;
const counts=new Map<string,number>();
for(const f of topology.faces){for(let i=0;i<f.length;i++){const key=[f[i],f[(i+1)%f.length]].sort((a,b)=>a-b).join(',');counts.set(key,(counts.get(key)??0)+1);}}
assert.equal(vertices.length,topology.vertexCount);assert(topology.eyelidLoops.length===2&&topology.eyelidLoops.every(a=>a.length===18));assert([...counts.values()].every(c=>c<=2));assert.equal([...counts.values()].filter(c=>c===1).length,86);assert(topology.mouthLoop.length===18&&topology.joy.length===vertices.length);
const b=await readFile('dist/willow-wardrobe.glb');
const scene=(await new GLTFLoader().parseAsync(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),'')).scene;
let skinned=0,zero=0,min=1,head: T.SkinnedMesh|undefined;let iris=0,hair=0;
scene.traverse(o=>{
 if(!(o instanceof T.SkinnedMesh))return;skinned++;
 const g=o.geometry,w=g.getAttribute('skinWeight'),n=g.getAttribute('normal');
 for(let j=0;j<w.count;j++){let sum=0;for(let k=0;k<4;k++){const wt=w.getComponent(j,k);assert(wt>=0&&Number.isFinite(wt));sum+=wt;}min=Math.min(min,sum);assert(Math.abs(1-sum)<2e-5);if(n&&(n.getX(j)**2+n.getY(j)**2+n.getZ(j)**2)<.5)zero++;}
 if(o.name.includes('Explicit_low_polygon_head'))head=o;
 if(o.name.includes('Iris_blue'))iris++;
 if(o.name.endsWith('_solid')||o.name==='Inner_scalp_curtain'||o.name==='Cream_crown')hair++;
});
assert(skinned>160&&head&&iris===2&&hair===20);
assert(head.geometry.getAttribute('uv').count===head.geometry.getAttribute('position').count);
assert(head.skeleton.bones.some(b=>b.name==='Head'));
assert(zero===0,'invalid normals '+zero);
console.log('Independent standard GLTFLoader:',{skinned,headVertices:head.geometry.getAttribute('position').count,headTriangles:head.geometry.index!.count/3,iris,hair,minWeight:min,invalidNormals:zero,semanticOpenings:topology.eyelidLoops.length+1});
