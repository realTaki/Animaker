'use strict';
const fs=require('node:fs'),path=require('node:path');
const R=__dirname,E=path.resolve(R,'../e27');
const {lab,paint,save}=require(path.join(E,'upstream','face.cjs'));
const fit=JSON.parse(fs.readFileSync(path.join(E,'candidate','Fit.json'),'utf8'));
const m=JSON.parse(fs.readFileSync(path.join(R,'measurement.json'),'utf8')),g=m.gauge;
const K=['maskTop','maskBack','temple','foreSet','chinSet'];
const probe={maskTop:1.58,maskBack:1.14,temple:Math.max(.87,fit.parameters.temple-.065),foreSet:Math.min(.1,fit.parameters.foreSet+.05),chinSet:.125}
function readOriginal(){const b=fs.readFileSync(path.join(E,'candidate','Fit.glb')),n=b.readUInt32LE(12),j=JSON.parse(b.subarray(20,20+n).toString()),B=b.subarray(28+n);return {j,acc(i){const a=j.accessors[i],v=j.bufferViews[a.bufferView],n=a.count*({VEC3:3,SCALAR:1}[a.type])*(a.componentType===5123?2:4),o=v.byteOffset+(a.byteOffset||0);return B.subarray(o,o+n)}}}
function native(o){const q=paint.shadingMesh(o),z=paint.prepare(q);return {P:Float32Array.from(q.v.flat(),x=>x*.075),F:z.tri}}
function measure(model){const q=native(model.objs.find(o=>o.name==='Surface')),P=[];for(let i=0;i<q.P.length;i+=3)P.push([q.P[i]*g.factor+g.offset_m[0],q.P[i+1]*g.factor+g.offset_m[1],q.P[i+2]*g.factor+g.offset_m[2]])
 return m.rows.map(r=>{
   if(r.mode==='top')return Math.min(...P.map(p=>240-(p[1]-g.target_m[1])*g.pixelsPerM))
   const y=g.target_m[1]+(240-(r.row+.5))/g.pixelsPerM;
   let lo=Infinity,hi=-Infinity;
   for(let k=0;k<q.F.length;k+=3){const f=[q.F[k],q.F[k+1],q.F[k+2]];for(let j=0;j<3;j++){let a=P[f[j]],b=P[f[(j+1)%3]],u=a[1]-y,v=b[1]-y;
    if(u===v||!((u<=0&&v>=0)||(u>=0&&v<=0)))continue;const t=-u/(v-u);
    const X=a[0]+t*(b[0]-a[0]),Z=a[2]+t*(b[2]-a[2]);
    const x=r.view===0?240+(X-g.target_m[0])*g.pixelsPerM:240-(Z-g.target_m[2])*g.pixelsPerM;
    lo=Math.min(lo,x);hi=Math.max(hi,x);
   }}
   if(!Number.isFinite(lo))return null;
   return r.mode==='halfWidth'?(hi-lo)/2:r.mode==='rearCut'?hi:lo;
 })
}
function build(p){return lab.build(p,fit.palette)}
const t=performance.now();const b=build(fit.parameters),orig=readOriginal();
const parity=b.objs.map((o,i)=>{const q=native(o),p=orig.j.meshes[0].primitives[i];const P=Buffer.from(q.P.buffer,q.P.byteOffset,q.P.byteLength),F=Buffer.from(q.F.buffer,q.F.byteOffset,q.F.byteLength);return {name:o.name,Pexact:P.equals(orig.acc(p.attributes.POSITION)),Iexact:F.equals(orig.acc(p.indices)),vertices:q.P.length/3,triangles:q.F.length/3}})
if(parity.length!==orig.j.meshes[0].primitives.length||parity.some(q=>!q.Pexact||!q.Iexact))throw Error('Frozen actual original forward parity failed; no probes/candidate');
const baseline=measure(b);const diff=baseline.map((x,i)=>x===null?Infinity:Math.abs(x-m.rows[i].baselinePx));
if(Math.max(...diff)>1e-6)throw Error('Baseline geometry measurement parity failed '+Math.max(...diff));
const rows=[];
for(const k of K){const mod=build({...fit.parameters,[k]:probe[k]}),actual=mod.p[k],y=measure(mod);
 if(Object.keys(fit.parameters).some(z=>z!==k&&fit.parameters[z]!==mod.p[z]))throw Error('Unexpected coupled control '+k);
 rows.push({control:k,before:fit.parameters[k],requested:probe[k],applied:actual,values:y,delta:y.map((v,i)=>v===null||baseline[i]===null?null:v-baseline[i]),elapsedSec:(performance.now()-t)/1000});
 console.log(k,actual,'max response',Math.max(...rows.at(-1).delta.filter(Number.isFinite).map(Math.abs)));
}
fs.writeFileSync(path.join(R,'sensitivity.json'),JSON.stringify({actualForwardParity:parity,baselineMaxMeasurementDifferencePx:Math.max(...diff),baseline,rows,buildCount:6,wallSec:(performance.now()-t)/1000},null,2),{flag:'wx'});

