import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {MeshBasicMaterial} from 'three';
import {sweptRibbon,sweptRibbonData} from '../../base/neutral-study/swept-ribbon.mjs';
const line=(centers,w)=>centers.map(([x,y,z],i)=>[[x-w[i],y,z],[x+w[i],y,z]]);
const straight=line([[0,0,0],[0,.04,0],[0,.08,0],[0,.12,0]],[.018,.019,.016,.0003]);
const hook=line([[0,0,0],[0,.045,0],[.005,.087,0],[.022,.108,.005],[.055,.100,.016],[.065,.076,.025]],[.012,.016,.015,.012,.006,.00025]);
const twisted=[
 [[-.014,0,0],[.014,0,0]],[[-.008,.04,-.009],[.020,.042,.010]],
 [[.007,.08,-.011],[.020,.080,.011]],[[.024,.12,0],[.0244,.12,.0004]]
];
// Reject ambiguous zero-direction frames, nonfinite guide data, fractional
// mesh dimensions and zero normal rather than silently emitting invalid faces.
const collinear=[[[0,0,0],[.02,0,0]],[[.04,0,0],[.06,0,0]],[[.08,0,0],[.10,0,0]]];
assert.throws(()=>sweptRibbonData(collinear,[1,0,0]),/Degenerate/);
assert.throws(()=>sweptRibbonData(straight,[0,0,0]),/Invalid/);
assert.throws(()=>sweptRibbonData(straight,[0,0,1],{samples:12.5}),/Invalid/);
assert.throws(()=>sweptRibbonData(straight,[0,0,1],{around:8.5}),/Invalid/);
assert.throws(()=>sweptRibbonData([[[NaN,0,0],[0,0,0]],...straight],[0,0,1]),/Invalid/);
let tests=[];
for(const [i,rows] of [straight,hook,twisted].entries()){
 const options={depth:.009,samples:36,around:18},normal=[0,0,1],d=sweptRibbonData(rows,normal,options);
 assert.equal(d.vertices.length,37*18+2);assert.equal(d.faces.filter(f=>f.length===4).length,36*18);assert.equal(d.faces.filter(f=>f.length===3).length,2*18);
 const map=new Map();for(let n=0;n<d.indices.length;n+=3){const f=d.indices.slice(n,n+3);for(let k=0;k<3;k++){const a=f[k],b=f[(k+1)%3],key=[a,b].sort((x,y)=>x-y).join(',');const l=map.get(key)??[];l.push(a<b);map.set(key,l);}}
 assert([...map.values()].every(x=>x.length===2&&x[0]!==x[1]));
 assert(d.sections.every(s=>s.halfWidth>0&&s.halfThickness>0&&Math.abs(s.tangent.reduce((v,x,k)=>v+x*s.side[k],0))<1e-5));
 const g=sweptRibbon('solid',rows,normal,new MeshBasicMaterial(),options).children[0].geometry;
 assert.deepEqual(Array.from(g.index.array),d.indices);assert.deepEqual(Array.from(g.attributes.position.array),Array.from(new Float32Array(d.vertices.flat())));
 tests.push({name:['straight','tight hook','twist'][i],vertices:d.vertices,indices:d.indices});
}
const p=spawnSync('python',['-B','-c',`import json,sys,numpy as np
sys.path.insert(0,'base/qa')
from strict_crossing_gate import exact
for item in json.load(sys.stdin):
 v=np.array(item['vertices'],float);f=np.array(item['indices'],int).reshape(-1,3)
 bad=exact(v,f,np.ones(len(f),bool))
 assert not len(bad),(item['name'],bad[:10])
 print(item['name'],len(f),'triangles, zero strict self-crossings')
`],{input:JSON.stringify(tests),encoding:'utf8'});process.stdout.write(p.stdout);process.stderr.write(p.stderr);assert.equal(p.status,0);
console.log('Actual quad/cap data and rendered solid agree; all manifold, outward consistent closed sections.');
