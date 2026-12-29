// Actual historical e21 observed controls on stdin; no source/target meshes,
// candidate positions or new camera observations enter this reproduction.
// Returns arrays only to independent private evaluator. No export or fitting.
import fs from 'node:fs';
import {facetedBrushSection,brushRing,sineTaper,smoothBrushSection} from '../../base/model/brush-math.mjs';
const obs=JSON.parse(fs.readFileSync(0,'utf8')), floor=.00025;
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const median=a=>{let q=a.slice().sort((a,b)=>a-b);return q[Math.floor(q.length/2)];};
function interpolate(x,y,u){
  if(u===0)return y[0];if(u===1)return y.at(-1);
  let k=0;while(k<x.length-2&&x[k+1]<u)k++;
  return y[k]+(u-x[k])*((y[k+1]-y[k])/(x[k+1]-x[k]));
}
const sec=facetedBrushSection(),editedSection=facetedBrushSection({ridgeX:.15});
const result={};
for(const lock of obs.locks){
 if(!lock.eligible)continue;
 const S=lock.stations.map(x=>[...x.slice(0,3),...x.slice(3).map(v=>Math.max(floor,v))]);
 if(S.length!==11)throw Error('Historical roster changed');
 const t=S.map(x=>(x[1]-S[0][1])/(S.at(-1)[1]-S[0][1]));
 if(t.some((x,i)=>i&&x<=t[i-1]))throw Error('Bad historical station ordering');
 const Q=Array.from({length:16},(_,i)=>Array.from({length:5},(_,k)=>interpolate(t,S.map(x=>x[k]),i===15?1:i*(1/15))));
 const axis=median(S.map(s=>s[3]))>=median(S.map(s=>s[4]))?0:2, minor=axis===0?2:0;
 const sign=median(S.map(s=>s[minor]))>=0?1:-1;
 const width=[0,0,0],depth=[0,0,0];width[axis]=1;depth[minor]=sign;
 // e21 is FIXED horizontal support frame, not the true guide tangent/RMF.
 const frame={width,depth,tangent:cross(width,depth)},ext=q=>[q[axis===0?3:4],q[axis===0?4:3]];
 const P=Q.flatMap(q=>brushRing(q.slice(0,3),frame,sec,...ext(q)));
 P.push(Q[0].slice(0,3),Q.at(-1).slice(0,3));
 // Replay the recorded e21 grid/center cap topology, NOT a new library mesher.
 let I=[];
 for(let i=0;i<15;i++)for(let j=0;j<8;j++){
  const a=i*8+j,b=i*8+(j+1)%8,c=a+8,d=b+8;I.push([a,b,c],[b,d,c]);
 }
 for(let i of [0,15])for(let j=0;j<8;j++){
  const k=128+Number(i===15),a=i*8+j,b=i*8+(j+1)%8;I.push(i===0?[k,b,a]:[k,a,b]);
 }
 const c=P[0].map((_,j)=>P.reduce((s,p)=>s+p[j],0)/P.length),
 A=P.map(p=>p.map((x,i)=>x-c[i])),v=I.reduce((s,[a,b,c])=>s+dot(A[a],cross(A[b],A[c])),0);
 if(v<0)I=I.map(([a,b,c])=>[a,c,b]);
 let localEdit=null;
 if(lock.name==='front-edge-1'){
  const j=8,q=Q[j];localEdit=P.map(p=>p.slice());
  brushRing(q.slice(0,3),frame,editedSection,...ext(q)).forEach((p,i)=>localEdit[j*8+i]=p);
  localEdit=localEdit.map(p=>p.map(Math.fround));
 }
 result[lock.name]={P:P.map(p=>p.map(Math.fround)),I,axis,minor,sign,Q,localEdit};
}
// Examples purely mathematical, for explanatory plots (not source samples).
const t=Array.from({length:101},(_,i)=>i/100);
console.log(JSON.stringify({locks:result,section:sec,editedSection,
  examples:{t,pointed:t.map(s=>sineTaper(s,{peak:.03,peakAt:.4})),broad:t.map(s=>sineTaper(s,{root:.03,peak:.03,peakAt:0})),
    depth:t.map(s=>sineTaper(s,{peak:.004,peakAt:.6})),
    smooth:smoothBrushSection({frontSteps:20,backSteps:12,edge:-1,back:-1,ridgeX:.25}),
    lens:smoothBrushSection({frontSteps:20,backSteps:12})}}));
