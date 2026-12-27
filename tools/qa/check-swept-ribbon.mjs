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

// Opt-in cubic path/RMF/flat-backed profile is tested independently from the
// historical sweptRibbon above. These are neutral synthetic guides, no角色 data.
import {Vector3,Quaternion} from 'three';
import {taperedLock,taperedLockData,sampleTaperedLockGuide} from '../../base/neutral-study/swept-ribbon.mjs';
{
 const profile=[[0,.009,.003],[.45,.013,.004],[1,0,0]],opt={profile,samples:16,archSteps:8,backSteps:2};
 const V=p=>new Vector3(...p),cubic=(a,b)=>({kind:'cubic-bezier',segments:[[a,a.map((x,k)=>x+(b[k]-x)/3),a.map((x,k)=>x+2*(b[k]-x)/3),b]]});
 const anchors=[[0,0,0],[.014,-.05,.014],[.05,-.099,.035],[.072,-.14,.07]];
 const authored=points=>{const p=points.map(V),t=p.map((q,i)=>i===0?p[1].clone().sub(q).normalize():i===p.length-1?q.clone().sub(p[i-1]).normalize():q.clone().sub(p[i-1]).normalize().add(p[i+1].clone().sub(q).normalize()).normalize());return {kind:'cubic-bezier',segments:p.slice(0,-1).map((q,i)=>{const h=q.distanceTo(p[i+1])*.28;return [q.toArray(),q.clone().addScaledVector(t[i],h).toArray(),p[i+1].clone().addScaledVector(t[i+1],-h).toArray(),p[i+1].toArray()]})}};
 const guide=authored(anchors),normal=[0,0,1];
 const stationCheck=(d,shape)=>{
  assert.equal(d.vertices.length,162);assert.equal(d.indices.length/3,320);assert.equal(d.faces.filter(f=>f.length===4).length,150);assert.equal(d.faces.filter(f=>f.length===3).length,20);
  const map=new Map();for(let i=0;i<d.indices.length;i+=3){const f=d.indices.slice(i,i+3);for(let j=0;j<3;j++){let a=f[j],b=f[(j+1)%3],key=[a,b].sort((x,y)=>x-y).join(','),list=map.get(key)??[];list.push(a<b);map.set(key,list)}}
  assert([...map.values()].every(q=>q.length===2&&q[0]!==q[1]));assert.equal(d.vertices.length-map.size+d.indices.length/3,2);
  assert.equal(new Set(d.vertices.map(v=>v.join(','))).size,d.vertices.length);assert.equal(d.indices.filter(i=>i===d.tipIndex).length,10);assert.deepEqual(d.vertices[d.tipIndex],d.sections.at(-1).center.map(Math.fround));
  assert.equal(d.sections.at(-1).halfWidth,0);assert.equal(d.sections.at(-1).thickness,0);assert(d.diagnostics.minTriangleArea>0&&d.diagnostics.minOutwardDot>0&&d.diagnostics.signedVolume>0);
  for(let i=0;i<d.ringCount;i++){
   const s=d.sections[i],t=V(s.tangent),n=V(s.normal),side=V(s.side),p=V(s.center),row=d.vertices.slice(i*10,(i+1)*10).map(q=>V(q).sub(p));
   assert(Math.abs(t.dot(n))<1e-9&&Math.abs(t.dot(side))<1e-9&&side.clone().cross(t).dot(n)>.99999999);assert(row.every(q=>Math.abs(q.dot(t))<1e-7));
   assert(Math.abs(Math.max(...row.map(q=>q.dot(side)))-Math.min(...row.map(q=>q.dot(side)))-2*s.halfWidth)<1e-7);
   assert(Math.abs(Math.max(...row.map(q=>q.dot(n)))-Math.min(...row.map(q=>q.dot(n)))-s.thickness)<1e-7);
   if(shape==='crescent'){assert([0,8,9].every(k=>Math.abs(row[k].dot(n))<1e-7));for(let j=0;j<=8;j++){const x=row[j].dot(side)/s.halfWidth;assert(Math.abs(row[j].dot(n)-s.thickness*(1-x*x))<1e-7)}}
  }
 };
 const cases=[['cubic straight',cubic([0,0,0],[0,-.12,0]),opt],['3D cubic crescent RMF',guide,opt],['3D cubic ellipse RMF',guide,{...opt,section:'ellipse'}],['3D cubic crescent fixed frame',guide,{...opt,frame:'fixed-normal'}],['same anchors uniform',{kind:'uniform-catmull-rom',points:anchors},opt],['same anchors centripetal',{kind:'centripetal-catmull-rom',points:anchors},opt]];
 const payload=[];const made=[];
 for(const [name,g,o]of cases){const d=taperedLockData(g,normal,o);stationCheck(d,o.section??'crescent');const m=taperedLock(name,g,normal,new MeshBasicMaterial(),o).geometry;assert.deepEqual(Array.from(m.attributes.position.array),d.vertices.flat());assert.deepEqual(Array.from(m.index.array),d.indices);assert(Array.from(m.attributes.normal.array).every(Number.isFinite));payload.push({name,vertices:d.vertices,indices:d.indices});made.push(d);}
 // Section-only and frame-only variants use precisely the same centres and budget.
 assert.deepEqual(made[1].sections.map(s=>s.center),made[2].sections.map(s=>s.center));assert.deepEqual(made[1].sections.map(s=>s.center),made[3].sections.map(s=>s.center));
 let rmfResidual=0,fixedResidual=0;
 for(let i=1;i<16;i++){for(const [n,d]of [[0,made[1]],[1,made[3]]]){const a=d.sections[i-1],b=d.sections[i];const transported=V(a.normal).applyQuaternion(new Quaternion().setFromUnitVectors(V(a.tangent),V(b.tangent)));const diff=transported.angleTo(V(b.normal));if(n)fixedResidual=Math.max(fixedResidual,diff);else rmfResidual=Math.max(rmfResidual,diff);}}
 assert(rmfResidual<1e-6&&fixedResidual>.001);
 // Nonuniform short/long anchors: uniform can overshoot; cubic handles and
 // centripetal are both valid alternatives, not a universal Bezier advantage.
 const uneven=[[0,0,0],[0,-.003,0],[0,-.078,0],[.01,-.12,.004]];
 function excursion(g){let q=uneven.map(V),m=0;for(const p of sampleTaperedLockGuide(g,256).stations){let j=Math.min(q.length-2,Math.floor(p.parameter*(q.length-1))),u=q[j+1].clone().sub(q[j]),len=u.length(),x=V(p.center).sub(q[j]).dot(u.normalize());m=Math.max(m,-x,x-len)}return m;}
 assert(excursion({kind:'uniform-catmull-rom',points:uneven})>.003);assert(excursion(authored(uneven))<1e-10);assert(excursion({kind:'centripetal-catmull-rom',points:uneven})<1e-10);
 const tightOpt={...opt,profile:[[0,.003,.001],[.5,.005,.0015],[1,0,0]]};
 assert.throws(()=>taperedLockData({kind:'uniform-catmull-rom',points:uneven},normal,tightOpt),/dense guide tangent reversal/);
 assert(taperedLockData(authored(uneven),normal,tightOpt).diagnostics.minDenseTangentDot>.99);
 assert(taperedLockData({kind:'centripetal-catmull-rom',points:uneven},normal,tightOpt).diagnostics.minDenseTangentDot>.99);
 // Guard malformed data, G1 joins, unsafe tips, frame and Float32 collapse.
 assert.throws(()=>taperedLockData(guide,normal,{...opt,profile:[[0,.01,.002],[1,.001,0]]}),/finish/);
 assert.throws(()=>taperedLockData(guide,normal,{...opt,profile:[[0,.009,.02],[1,0,0]]}),/thin/);
 assert.throws(()=>taperedLockData(guide,normal,{...opt,profile:[[0,.009,.003],[.5,.01,.002],[.4,.01,.002],[1,0,0]]}),/increasing/);
 assert.throws(()=>taperedLockData(guide,[0,0,0],opt),/hint/);
 assert.throws(()=>taperedLockData(guide,[0,,1],opt),/resolution/);
 assert.throws(()=>taperedLockData({kind:'cubic-bezier',segments:[[[0,0,0],[0,,0],[0,-.08,0],[0,-.12,0]]]},normal,opt),/segments/);
 assert.throws(()=>taperedLockData({kind:'uniform-catmull-rom',points:[[0,0,0],,[0,-.12,0]]},normal,opt),/anchors/);
 assert.throws(()=>taperedLockData(guide,normal,{...opt,profile:[[0,.009,.003],,[1,0,0]]}),/profile rows/);
 assert.throws(()=>taperedLockData(cubic([0,0,0],[0,-.12,0]),[0,-1,0],opt),/parallel/);
 assert.throws(()=>taperedLockData(guide,normal,{...opt,samples:16.5}),/samples/);
 assert.throws(()=>taperedLockData(guide,normal,{...opt,archSteps:0}),/resolution/);
 assert.throws(()=>taperedLockData(guide,normal,{...opt,archSteps:7}),/resolution/);
 assert.throws(()=>taperedLockData({...guide,segments:[[...guide.segments[0].slice(0,3),[4,3,2]],...guide.segments.slice(1)]},normal,opt),/joins/);
 assert.throws(()=>taperedLockData(cubic([0,0,0],[0,0,0]),normal,opt),/handle/);
 assert.throws(()=>taperedLockData(cubic([1000000,0,0],[1000000,-.12,0]),normal,opt),/Float32|degenerate/);
 // Two individually valid overlapping locks still produce true cross-primitive intersections.
 const overlapA=taperedLockData(cubic([0,-.05,0],[0,.05,0]),normal,opt),overlapB=taperedLockData(cubic([-.045,0,.0015],[.045,0,.0015]),normal,opt);
 const input={parts:payload,overlap:[overlapA,overlapB].map(s=>({vertices:s.vertices,indices:s.indices}))};
 const py=spawnSync('python',['-B','-c',`import json,sys,numpy as np
sys.path.insert(0,'base/qa')
from strict_crossing_gate import exact,cross_exact
q=json.load(sys.stdin)
def unpack(x):return np.asarray(x['vertices'],float),np.asarray(x['indices'],int).reshape(-1,3)
for x in q['parts']+q['overlap']:
 v,f=unpack(x);assert len(exact(v,f,np.ones(len(f),bool)))==0,x.get('name','overlap single')
(a,fa),(b,fb)=map(unpack,q['overlap']);hits=cross_exact(a,fa,b,fb);assert len(hits)>0;print('New actual tapered-lock fixture: independent overlap detects',len(hits),'strict cross pairs; all eight individual solids zero')
`],{input:JSON.stringify(input),encoding:'utf8'});process.stdout.write(py.stdout);process.stderr.write(py.stderr);assert.equal(py.status,0);
 console.log('One-apex actual tapered-lock topology, equal-budget curve families, flat back, rotation-minimizing frame, and guarded negative fixtures passed.');
}
