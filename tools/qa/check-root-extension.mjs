import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
import {writeFile} from 'node:fs/promises';
import {sweptRibbonData} from '../../base/neutral-study/swept-ribbon.mjs';
import {extendClosedRoot} from '../../base/neutral-study/extend-root.mjs';
import {spawnSync} from 'node:child_process';
// Test-only directed edge/connectedness assertion, without depending on a
// second production mesh operator or any character-specific topology.
function assertClosedConnected(mesh){
 const edges=new Map(),adj=mesh.vertices.map(()=>new Set());
 for(const f of mesh.faces){assert(f.length>=3&&new Set(f).size===f.length);for(let i=0;i<f.length;i++){const a=f[i],b=f[(i+1)%f.length],key=[a,b].sort((x,y)=>x-y).join(':');adj[a].add(b);adj[b].add(a);const values=edges.get(key)??[];values.push(a<b);edges.set(key,values);}}
 assert([...edges.values()].every(v=>v.length===2&&v[0]!==v[1]));
 const seen=new Set([0]),stack=[0];while(stack.length){for(const b of adj[stack.pop()])if(!seen.has(b)){seen.add(b);stack.push(b);}}assert.equal(seen.size,mesh.vertices.length);
}
export function verifyRootExtension(old,newer){
 const SS=old.stations??(old.sections.length-1),A=old.around??((old.vertices.length-2)/(SS+1)),N=(SS+1)*A,L=newer.rootExtendedRings,J=L*A;
 assert(L>0);assert.equal(newer.vertices.length,old.vertices.length+J);
 assert.deepEqual(newer.vertices.slice(J,J+N),old.vertices.slice(0,N));
 assert.deepEqual(newer.vertices.at(-1),old.vertices.at(-1));
 const pair=uv=>typeof uv[0]==='number'?Array.from({length:uv.length/2},(_,i)=>uv.slice(i*2,i*2+2)):uv;
 const aUV=pair(old.uv),bUV=pair(newer.uv);assert.equal(typeof old.uv[0],typeof newer.uv[0]);
 assert.deepEqual(bUV.slice(J,J+N),aUV.slice(0,N));assert.deepEqual(bUV.at(-1),aUV.at(-1));assert.deepEqual(bUV.at(-2),aUV.at(-2));
 const S=new Set();for(let i=0;i<newer.indices.length;i+=3)S.add(newer.indices.slice(i,i+3).join(':'));
 let faces=0,removed=0;
 for(let i=0;i<old.indices.length;i+=3){const tri=old.indices.slice(i,i+3);if(tri.includes(N)){removed++;continue}assert(S.has(tri.map(x=>x+J).join(':')));faces++}
 assert.equal(removed,A);
 assertClosedConnected(newer);
 return {addedVertices:J,preservedBodyVertices:N,preservedTerminal:true,preservedUVs:N+2,preservedTriangles:faces,replacedRootCap:removed}
}
export function runRootExtensionFixture(){
const d=sweptRibbonData([[[-.04,1,0],[.04,1,0]],[[-.065,.65,.03],[.065,.65,.03]],[[-.05,.32,.04],[.05,.32,.04]],[[-.001,0,.06],[.001,0,.06]]],[0,0,1],{samples:28,around:16,depth:.02});
const oldImage=JSON.stringify(d);const e=extendClosedRoot(d,[[0,1.32,-.034],[0,1.16,-.02]],[.03,.65]);assert.equal(JSON.stringify(d),oldImage);console.log({fixture:verifyRootExtension(d,e)});
assert.throws(()=>extendClosedRoot(d,[[0,1.2,0]],[0]),/Invalid/);
assert.throws(()=>extendClosedRoot(d,[[0,1.2,NaN]],[.5]),/Invalid/);
assert.throws(()=>extendClosedRoot(d,[[0,.8,0]],[.5]),/reversing/);
assert.throws(()=>extendClosedRoot(d,[[0,1.2,0],[0,1.2,0]],[.15,.5]),/reversing/);
assert.throws(()=>extendClosedRoot({...d,uv:d.uv.slice(2)},[[0,1.2,0]],[.5]),/UVs/);
assert.equal(e.uvLayout,'flat');
assert.throws(()=>extendClosedRoot({...d,skinWeights:[]},[[0,1.2,0]],[.5]),/Unsupported vertex attribute/);
const pp={...d,uv:Array.from({length:d.uv.length/2},(_,i)=>[(i%19)*.027,.1+(i%13)*.031])};const pe=extendClosedRoot(pp,[[0,1.32,-.034],[0,1.16,-.02]],[.03,.65],{uvLayout:'paired'});verifyRootExtension(pp,pe);assert.equal(pe.uvLayout,'paired');

const report=spawnSync('python',['-B','-c',`import json,sys,numpy as np
sys.path.insert(0,'base/qa')
from strict_crossing_gate import exact
for item in json.load(sys.stdin):
 p=np.asarray(item['vertices'],float);f=np.asarray(item['indices'],int).reshape(-1,3)
 bad=exact(p,f,np.ones(len(f),bool));assert not len(bad),bad[:12]
 print(len(f),'real triangles, zero strict crossings')
`],{input:JSON.stringify([e,pe]),encoding:'utf8'});process.stdout.write(report.stdout);process.stderr.write(report.stderr);assert.equal(report.status,0);
return {fixture:e,baseline:d};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){const {fixture}=runRootExtensionFixture();if(process.argv[2])await writeFile(process.argv[2],JSON.stringify({vertices:fixture.vertices,faces:Array.from({length:fixture.indices.length/3},(_,i)=>fixture.indices.slice(3*i,3*i+3))}));}
