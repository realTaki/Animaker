import fs from 'node:fs';import path from 'node:path';
const R=process.argv[2],D=path.dirname(new URL(import.meta.url).pathname);
const {namedRailTable,pairedSheetGrid,closedPairedSheet,selectCommonSheetRows}=await import(R+'/base/model/paired-sheet.mjs');
const raw=JSON.parse(fs.readFileSync(D+'/stage/hair-guides.json'));const table=namedRailTable(raw.rails);let meshes=[],log=[];
const unit=p=>{const l=Math.hypot(...p);return l?p.map(x=>x/l):[0,1,0]};
const sub=(a,b)=>a.map((x,i)=>x-b[i]),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const sm=t=>{t=Math.max(0,Math.min(1,t));return t*t*(3-2*t)};
const srgb=c=>c.map(x=>{x/=255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4});
function color(q,t,u,which,index){
 let c=q.kind==='under'?[48,78,147]:[38,49,73];if(which==='back'&&q.underblue&&t>.39)c=[37,67,132];
 const dark=.76+.24*Math.sin(Math.PI*u)**.7,phase=.022*Math.sin(index*2.31),band=(.40*Math.exp(-(((t-.28-phase-.035*(u-.5))/.055)**2))+.27*Math.exp(-(((t-.73+phase+.045*(u-.5))/.060)**2)))*Math.sin(Math.PI*u)**.7;
 c=c.map((x,k)=>Math.min(255,x*dark+band*[42,56,82][k]+(index%3-1)*2));return srgb(c);
}
for(let k=0;k<raw.pieces.length;k++){
 const q=raw.pieces[k];console.log('building',q.name);let grid=pairedSheetGrid(table,{left:q.left,right:q.right,stations:q.stations,frontU:[0,.16,.34,.53,.76,1],backU:[0,.26,.52,.77,1],frontHeight:q.frontHeight,backDepth:q.backDepth,outwardHint:q.outwardHint,allowInferred:true,frontProfile:[[0,0],[.2,.55],[.47,1],[.75,.63],[1,0]],backProfile:[[0,0],[.35,.92],[.7,.78],[1,0]]});
 if(grid.status!=='qualified')throw Error(q.name+' '+grid.reason);
 // Keep every shared crown station. Row reduction is per-independent lower rail after those common rows.
 const required=q.sharedRearRows?Array.from({length:q.sharedRearRows},(_,i)=>i):q.sharedCrownSourceBoundary?[0,1,2,3,4,5,6,7]:[0,2,4,6];
 const keep=selectCommonSheetRows([grid],{tolerance:.00055,required});
 if(keep.indices.length<grid.stations.length){
  grid={...grid,stations:keep.stations,front:keep.indices.map(i=>grid.front[i]),back:keep.indices.map(i=>grid.back[i]),widths:keep.indices.map(i=>grid.widths[i]),frontHeight:keep.indices.map(i=>grid.frontHeight[i]),backDepth:keep.indices.map(i=>grid.backDepth[i])};
 }
 // Actual same-point apex at nonzero world origin: normalize only exact zero-width, zero-thickness rows.
 // Floating linear combinations of identical coordinates can differ by a ULP; preserve authored apex identity.
 for(let i=0;i<grid.stations.length;i++)if(grid.widths[i]===0&&grid.frontHeight[i]===0&&grid.backDepth[i]===0){const p=grid.front[i][0];grid.front[i]=grid.front[i].map(()=>p.slice());grid.back[i]=grid.back[i].map(()=>p.slice());}
 let out;try{out=closedPairedSheet(grid);}catch(e){throw Error(q.name+': '+e.message);}let N=out.P.map(()=>[0,0,0]),UV=out.P.map(()=>[.5,.5]),C=out.P.map(()=>srgb([38,49,73]));
 for(const f of out.F){let n=cross(sub(out.P[f[1]],out.P[f[0]]),sub(out.P[f[2]],out.P[f[0]]));for(const j of f)N[j]=N[j].map((v,k)=>v+n[k]);}
 N=N.map(unit);const frontCount=grid.frontU.length;
 for(let i=0;i<out.rings.length;i++){
  const ring=out.rings[i],t=grid.stations[i];
  for(let j=0;j<ring.length;j++){
   const u=ring.length===1?.5:j<frontCount?grid.frontU[j]:grid.backU[grid.backU.length-2-(j-frontCount)];const side=j<frontCount?'front':'back';let a=ring[j];UV[a]=[u,t];C[a]=color(q,t,u,side,k);
  }
 }
 // Shared physical rest-space weight field: same exact position -> same tuple, root stations entirely Head.
 const jointNames=['Head','spine_03','NewHairL_0','NewHairR_0']; // 4 slots; use main side motion on both sides, no hidden slot overwrite
 // Upper sheets follow head. Long leaves two opposed symmetric bone roots; exact shared crown positions rigid.
 const JW=out.P.map(p=>{const t=sm((1.50-p[1])/.16),x=sm((p[0]+.035)/.07);return [1-t,.88*t,.12*t*x,.12*t*(1-x)];});
 meshes.push({name:q.name,P:out.P,N,UV,I:out.F,C,jointNames,JW,morph:{},material:'HairMat',metadata:{kind:q.kind,sharedCrownRows:q.sharedCrownSourceBoundary,sourceControls:raw.sourceCoverage,closed:true,volume:out.signedVolume,originalStations:q.stations.length,retainedStations:grid.stations.length,keepIndices:keep.indices,railIndices:out.railIndices}});
 log.push({name:q.name,V:out.P.length,T:out.F.length,originalRows:q.stations.length,keptRows:grid.stations.length,volume:out.signedVolume,sampledError:keep.maxOriginalSampleDeviation});
}
fs.writeFileSync(D+'/stage/hair.json',JSON.stringify({meshes,guideSource:raw.source,parts:log}));fs.writeFileSync(D+'/stage/hair-receipt.json',JSON.stringify({parts:log,triangles:log.reduce((s,q)=>s+q.T,0)},null,2));console.log('hair',log.length,log.reduce((s,q)=>s+q.T,0),log);
