import { readFileSync, writeFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
if (!process.env.ANIMAKE_REPO) throw new Error('Set ANIMAKE_REPO to the pinned checkout');
const { sweptRibbonData } = await import(pathToFileURL(resolve(process.env.ANIMAKE_REPO, 'base/neutral-study/swept-ribbon.mjs')).href);
const obs=JSON.parse(readFileSync(new URL('./observations/observed-controls.json',import.meta.url),'utf8'));
const med=a=>{const x=a.slice().sort((a,b)=>a-b);return x[Math.floor(x.length/2)]};
const rows=[];
for(const q of obs.locks.filter(x=>x.eligible)){
 const t=performance.now(),S=q.stations.map(x=>[...x.slice(0,3),...x.slice(3).map(v=>Math.max(.00025,v))]);
 const axis=med(S.map(a=>a[3]))>=med(S.map(a=>a[4]))?0:2;
 const minor=axis===0?4:3,major=axis===0?3:4;
 const guides=S.map(a=>{const l=a.slice(0,3),r=l.slice();l[axis]-=a[major];r[axis]+=a[major];return [l,r]});
 const depth=med(S.map(a=>a[minor])),normal=axis===0?[0,0,1]:[1,0,0];
 try{
  const d=sweptRibbonData(guides,normal,{depth,samples:15,around:8});
  rows.push({name:q.name,valid:true,axis,depth,sections:d.sections,vertices:d.vertices,indices:d.indices,seconds:(performance.now()-t)*1e-3});
 }catch(e){rows.push({name:q.name,valid:false,reason:String(e),seconds:(performance.now()-t)*1e-3})}
}
writeFileSync(new URL('./private-candidates/stock-sweep.json',import.meta.url),JSON.stringify(rows));
