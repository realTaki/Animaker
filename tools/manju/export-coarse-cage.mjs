// A real low-poly, open-neck, closed-crown editable mesh, followed by
// topology-independent subdivision. Exports pure numeric coordinates; input
// source reference pixels are not required by the asset.
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import assert from 'node:assert/strict';
import {connectedSculptPoint} from '../../reference/manju/model.mjs';
import {subdivideMesh} from '../../base/neutral-study/subdivide-quad.mjs';
const out=process.argv[2];if(!out)throw Error('Usage: export-coarse-cage.mjs OUT');await mkdir(out,{recursive:true});
const N=24,F=40/140,stations=['neck-base','neck-clavicle','neck-lower','neck-column','neck-root','underchin','mandible','head-blend','head-junction'];
const levels=[...stations.map((_,i)=>F*i/(stations.length-1)),...Array.from({length:9},(_,i)=>F+(1-F)*(i+1)/10)];
const L=levels.length;
const vertices=[],faces=[];
for(let j=0;j<L;j++)for(let i=0;i<N;i++)vertices.push(connectedSculptPoint(i/N,levels[j]));
for(let j=0;j<L-1;j++)for(let i=0;i<N;i++)faces.push([j*N+i,j*N+(i+1)%N,(j+1)*N+(i+1)%N,(j+1)*N+i]);
// A real shared crown cap, rather than a second duplicate UV-seam ring.
const pole=vertices.length,pt=connectedSculptPoint(0,1);vertices.push([0,pt[1],0]);
for(let i=0;i<N;i++)faces.push([(L-1)*N+i,(L-1)*N+(i+1)%N,pole]);
let mesh={vertices,faces};const report=[];
const semanticRings=Object.fromEntries(stations.map((name,i)=>[name,Array.from({length:N},(_,j)=>i*N+j)]));
await writeFile(join(out,'editable-head-neck.json'),JSON.stringify({schema:'head-neck-v2',mirroredAngularSlots:N,semanticRings,vertices,faces},null,0));

for(let k=0;k<3;k++){
 const e=new Map();for(const f of mesh.faces)for(let j=0;j<f.length;j++){const a=f[j],b=f[(j+1)%f.length],key=a<b?a+':'+b:b+':'+a;e.set(key,(e.get(key)||0)+1)}
 assert([...e.values()].every(x=>x<=2));
 const b=[...e.values()].filter(x=>x===1).length;
 assert.equal(b,N*2**k,'Only basal neck ring remains open after subdivision');
 const m={level:k,vertices:mesh.vertices.length,faces:mesh.faces.length,boundaryEdges:b};
 report.push(m);await writeFile(join(out,'level-'+k+'.json'),JSON.stringify(mesh));if(k<2)mesh=subdivideMesh(mesh);
}
await writeFile(join(out,'manifest.json'),JSON.stringify({method:'Catmull-Clark on explicit vertex coordinates and faces',landmarks:{neckRim:Array.from({length:N},(_,i)=>i),crownVertex:pole,semanticRings},report},null,2));console.log(report);
