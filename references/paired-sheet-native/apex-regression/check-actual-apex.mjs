/** Real Manju role-data regression, NOT a new modeling fit. Input files external. */
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const [before,after,guide,originalMesh,out]=process.argv.slice(2);
const hash=p=>createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const dataHash=x=>createHash('sha256').update(JSON.stringify(x)).digest('hex');
assert.equal(hash(before),'ed713cd6b717f9f9cbf653d39e896f981bfb8f1866808a63e54593081c955ad1');
assert.equal(hash(after),'ad82f5aad940d26f9e792f45200dae15afa76cce8192753d2ed4b616829e53ea');
assert.equal(hash(guide),'5f46df60eb004b4df77560203b0dd1f2a75b0d938d9eca7a240182f7664969b5');
assert.equal(hash(originalMesh),'45e969a29af4f99823e4adc9b03891856e0a7b2c3c1fbfb4e583880fe6e57316');
const A=await import(pathToFileURL(before)),B=await import(pathToFileURL(after));
const root=JSON.parse(fs.readFileSync(guide,'utf8')),ref=JSON.parse(fs.readFileSync(originalMesh,'utf8'));assert.equal(root.locks.length,28);assert.equal(ref.results.length,28);
const bit=new DataView(new ArrayBuffer(8));const order=x=>{bit.setFloat64(0,x);const i=bit.getBigUint64(0);return (i>>63n)?~i:i};
const absBig=x=>x<0n?-x:x;
const rows=[];
for(let j=0;j<root.locks.length;j++){
 const l=root.locks[j],r=ref.results[j],t=l.stations,names=[l.name+'.left',l.name+'.right'];assert.equal(l.name,r.name);
 // Exact role adapter input construction intentionally retained, not refit.
 const raw=Object.fromEntries(names.map((n,k)=>[n,t.map((s,i)=>[s,k?l.railRight[i]:l.railLeft[i],'inferred'])]));
 const options={left:names[0],right:names[1],stations:t,frontU:[0,.19,.38,.62,.81,1],backU:[0,.28,.50,.72,1],
  frontHeight:t.map((s,i)=>[s,l.frontHeight[i]]),backDepth:t.map((s,i)=>[s,l.backDepth[i]]),outwardHint:t.map((s,i)=>[s,l.normalHints[i]]),maxDepthToWidth:.46,allowInferred:true};
 const ua=A.namedRailTable(raw),ub=B.namedRailTable(raw);
 const ga=A.pairedSheetGrid(ua,options),gb=B.pairedSheetGrid(ub,options);
 const fields=['status','left','right','stations','frontU','backU','widths','frontHeight','backDepth','sectionDirections','railSamples','scope'];
 for(const k of fields)assert.deepStrictEqual(ga[k],gb[k],l.name+' '+k);
 const stat={actualApexStations:0,oldApexRowsWithDrift:0,oldApexPointsWithDrift:0,oldApexComponentsWithDrift:0,oldMaxAbsDeltaM:0,oldMaxULP:0,nonApexRowsExact:0};
 function compareGrid(a,b,dense){
  for(const k of fields)assert.deepStrictEqual(a[k],b[k],l.name+' '+k);
  for(let i=0;i<a.stations.length;i++){
   if(a.widths[i]!==0){assert.deepStrictEqual(a.front[i],b.front[i]);assert.deepStrictEqual(a.back[i],b.back[i]);if(dense)stat.nonApexRowsExact++;continue;}
   assert.ok(i===0||i===a.stations.length-1);assert.equal(a.frontHeight[i],0);assert.equal(a.backDepth[i],0);
   const p=a.railSamples.left[i].point;assert.deepStrictEqual(p,a.railSamples.right[i].point);
   assert.deepStrictEqual(b.front[i],b.front[i].map(()=>p));assert.deepStrictEqual(b.back[i],b.back[i].map(()=>p));
   assert.equal(new Set([...b.front[i],...b.back[i]]).size,b.frontU.length+b.backU.length);
   if(dense){stat.actualApexStations++;let drift=false;for(const q of [...a.front[i],...a.back[i]]){
    let pd=false;for(let k=0;k<3;k++)if(q[k]!==p[k]){pd=true;stat.oldApexComponentsWithDrift++;stat.oldMaxAbsDeltaM=Math.max(stat.oldMaxAbsDeltaM,Math.abs(q[k]-p[k]));stat.oldMaxULP=Math.max(stat.oldMaxULP,Number(absBig(order(q[k])-order(p[k]))));}
    if(pd){stat.oldApexPointsWithDrift++;drift=true;}}
    if(drift)stat.oldApexRowsWithDrift++;
   }
  }
 }
 compareGrid(ga,gb,true);
 const qa=A.selectCommonSheetRows([ga],{tolerance:.00075,required:l.crownRequired}),qb=B.selectCommonSheetRows([gb],{tolerance:.00075,required:l.crownRequired});
 assert.deepStrictEqual(qa,r.selection);assert.deepStrictEqual(qb.indices,r.selectedIndices);assert.deepStrictEqual(qb.stations,r.gridRows);
 assert.ok(l.crownRequired.every(i=>qb.indices.includes(i))&&qb.maxOriginalSampleDeviation<=.00075+1e-15);
 const aa=A.pairedSheetGrid(ua,{...options,stations:qa.stations}),bb=B.pairedSheetGrid(ub,{...options,stations:qb.stations});compareGrid(aa,bb,false);
 let oldClosure='PASS';try{A.closedPairedSheet(aa);}catch(e){assert.equal(String(e),'RangeError: Invalid collapsed sheet station');oldClosure=String(e)}
 // Verify the *old role adapter's* precise limited correction reproduces its
 // exact frozen reference; then compare the new unmodified library output.
 for(const i of [0,qa.stations.length-1])if(aa.widths[i]===0){const p=aa.front[i][0].slice();aa.front[i]=aa.front[i].map(()=>p.slice());aa.back[i]=aa.back[i].map(()=>p.slice())}
 assert.deepStrictEqual(A.closedPairedSheet(aa),r.mesh);
 const got=B.closedPairedSheet(bb);assert.deepStrictEqual(got,r.mesh);
 rows.push({name:l.name,oldClosure,...stat,selectedRows:qb.indices.length,requiredRows:l.crownRequired.length,selectionIndicesAndStationsExact:true,oldMaxOriginalSampleDeviationM:qa.maxOriginalSampleDeviation,newMaxOriginalSampleDeviationM:qb.maxOriginalSampleDeviation,physicalV:got.P.length,physicalT:got.F.length,nativeReferenceMeshSHA:dataHash(r.mesh),meshExactIncludingP_I_Rings_Rails_Volume:true});
}
const sums={};for(const k of ['actualApexStations','oldApexRowsWithDrift','oldApexPointsWithDrift','oldApexComponentsWithDrift','nonApexRowsExact','physicalV','physicalT'])sums[k]=rows.reduce((a,r)=>a+r[k],0);
const rec={scope:'Exact actual Manju role authoring control replay. Before library without local workaround, prior adapter exact and after library unmodified; no fit, source acquisition, role change or artistic/clearance claim. Numeric shape from actual authored guide, not ground truth.',beforeSHA:hash(before),afterSHA:hash(after),guideSHA:hash(guide),frozenLocalAdapterGeometrySHA:hash(originalMesh),locks:rows,sums,oldClosureFails:rows.filter(r=>r.oldClosure!=='PASS').length,newClosurePasses:rows.length,maxULP:Math.max(...rows.map(r=>r.oldMaxULP)),maxAbsDeltaM:Math.max(...rows.map(r=>r.oldMaxAbsDeltaM)),maxSampleDeviationDeltaM:Math.max(...rows.map(r=>Math.abs(r.newMaxOriginalSampleDeviationM-r.oldMaxOriginalSampleDeviationM))),allSampleSelectionsAndRequiredRowsExact:true,allFrozenMeshNumericValuesExact:true};
assert.ok(rec.oldClosureFails>0);fs.writeFileSync(out,JSON.stringify(rec,null,2)+'\n');console.log(JSON.stringify({sums:rec.sums,oldClosureFails:rec.oldClosureFails,newClosurePasses:rec.newClosurePasses,maxULP:rec.maxULP,maxDelta:rec.maxAbsDeltaM,maxSampleDeviationDeltaM:rec.maxSampleDeviationDeltaM},null,2));
