// Private data enters on stdin; no source geometry or controls written to disk.
// Only evaluated point arrays return on stdout to the independent evaluator.
import fs from 'node:fs';
import {bspline,splineBasis,transportFrames} from '../../base/model/curve-math.mjs';
import {coonsPatch,ruledPoint,sweepPoint} from '../../base/model/surface-math.mjs';
const a=JSON.parse(fs.readFileSync(0,'utf8'));
const calc=(p,t)=>bspline(p,t,{degree:3});
const curve=a.hair.t.map(t=>calc(a.hair.controls,t));
const basis=a.hair.t.map(t=>splineBasis(a.hair.controls.length,3,t));
const T=a.tail.t,centers=T.map(t=>calc(a.tail.controls,t)),radii=T.map(t=>calc(a.tail.radius,t)[0]);
const tangents=T.map(t=>{
 const p=calc(a.tail.controls,Math.max(0,t-1e-5)), q=calc(a.tail.controls,Math.min(1,t+1e-5));
 return q.map((x,i)=>x-p[i]);
});
const frames=transportFrames(tangents,a.tail.rootWidth);
const rings=centers.map((p,i)=>radii[i]<0?null:Array.from({length:10},(_,j)=>sweepPoint(p,frames[i],
  [Math.cos(2*Math.PI*j/10),Math.sin(2*Math.PI*j/10)],[radii[i],radii[i]])));
const line=(ps,t)=>{
 const q=t*(ps.length-1),i=Math.min(ps.length-2,Math.floor(q)),v=q-i;
 return ps[i].map((x,k)=>(1-v)*x+v*ps[i+1][k]);
};
const {bottom,top,left,right}=Object.fromEntries(Object.entries(a.patch).map(([key,p])=>[key,t=>line(p,t)]));
const patch=coonsPatch({bottom,top,left,right});
const v=Array.from({length:a.patch.left.length},(_,i)=>i/(a.patch.left.length-1)),
 u=Array.from({length:a.patch.bottom.length},(_,i)=>i/(a.patch.bottom.length-1));
const coons=v.map(y=>u.map(x=>patch(x,y))),ruled=v.map(y=>u.map(x=>ruledPoint(left,right,y,x)));
console.log(JSON.stringify({curve,basis,centers,radii,rings,frames,coons,ruled}));
