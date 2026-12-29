/** Actual Willow fixed-rail replay, with exact-role data external; no fit/export/role edits. */
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const [before,after,role,privateOut,receiptOut]=process.argv.slice(2);
const sha=p=>createHash('sha256').update(fs.readFileSync(p)).digest('hex');
assert.equal(sha(before),'ed713cd6b717f9f9cbf653d39e896f981bfb8f1866808a63e54593081c955ad1');
assert.equal(sha(after),'4fb3e045f2fe04f04091ef0d082fba5974aa7db21ccf2eac7b5ab7fe4b7cb379');
const sourceHashes={
 'spatial-rails-v2.json':'d1a0f338fb2142f016ff84cae5e305cfc97b210f492a228e5236339f3600c634',
 'spatial-rails-v3.json':'091eed7501ab20a7cad73704a324f3a426baba96a6775e51555bcb1100dd00e1',
 'new-hair-meshes-v2.json':'78162df6f02f736186bebaad423dff60a0c0360bb07214c8c17d8f1b76fce9aa',
 'new-hair-meshes-v2-matched-diagnostic.json':'75396b92af3770fb82eddce4a62c9d288faf57b54dfcb503ce65703b79b5c625',
 'new-hair-meshes-v3.json':'c7dabd6fdb0d5d4074784a1940e3aef91424e466fd55e0cdcc2603454dd1b9f7',
 'sheet-receipt-v2.json':'900b0fc9f2584e1fe4ef7badf8edeab9a0fea7662e2ef8dbc746a81d264015fd',
 'sheet-receipt-v2-matched-diagnostic.json':'5e2e6a4e889ba28ba8980ecace15b81db2418335a070587e7827191ca0b65690',
 'sheet-receipt-v3.json':'1c901cacccac6db94b58192653f339654a3b362da55eb18f6167c2ccf4fc3f9c',
 'build-sheets-v2.mjs':'2b54786c71ba8e13248990fe66d60dd12d9217dd39b4e7afb26818d78efa7566',
 'build-sheets-v3.mjs':'22844293c06398aff1d65a85a214737aa6af8dc5b832e95ccf7b7ebe7382f8a6',
 'matched-diagonal-check.json':'f571e374676c21687030fea59ebe91aa777b7d51b1fafb02bb493353fbe95f13'};
for(const [f,h]of Object.entries(sourceHashes))assert.equal(sha(path.join(role,f)),h,f);
const read=f=>JSON.parse(fs.readFileSync(path.join(role,f),'utf8'));
const A=await import(pathToFileURL(before)),B=await import(pathToFileURL(after));
// Retain exact role-local grid construction and sampling/tolerance roster.
function make(mod,l,matched){
 const t=l.stations,table=mod.namedRailTable({left:t.map((x,i)=>[x,l.left[i],'inferred']),right:t.map((x,i)=>[x,l.right[i],'inferred'])});
 const under=l.name.startsWith('Crown underlap |'),major=l.name.startsWith('Rear |');
 const frontU=matched?(under?[0,.30,.70,1]:major?[0,.15,.40,.60,.85,1]:[0,.18,.5,.82,1]):(under?[0,.25,.5,.75,1]:[0,.11,.28,.5,.72,.89,1]);
 const backU=matched?frontU.slice():major?[0,.25,.5,.75,1]:[0,.5,1];
 const prof=l.side==='rear'?[[0,0],[.11,.38],[.28,.92],[.5,1],[.72,.79],[.89,.36],[1,0]]:[[0,0],[.11,.38],[.28,.83],[.5,1],[.72,.86],[.89,.38],[1,0]];
 const g=mod.pairedSheetGrid(table,{left:'left',right:'right',stations:t,frontU,backU,frontHeight:t.map((x,i)=>[x,l.frontHeight[i]]),backDepth:t.map((x,i)=>[x,l.backDepth[i]]),frontProfile:prof,backProfile:[[0,0],[.25,.72],[.5,1],[.75,.72],[1,0]],sectionDirection:t.map((x,i)=>[x,l.sectionDirections[i]]),allowInferred:true,maxDepthToWidth:.50});
 assert.equal(g.status,'qualified');return g;
}
function select(mod,grids,source){
 for(const tolerance of [.00055,.00070,.00085,.00100,.00125,.00150,.00185,.00225,.00275,.00325,.0040,.0048,.0056]){
  const rows=grids.map((g,i)=>mod.selectCommonSheetRows([g],{tolerance,required:source[i].source_required_rows}));
  const est=rows.reduce((s,q,i)=>s+2*(grids[i].frontU.length+grids[i].backU.length-2)*q.indices.length,0);
  if(est<=12480)return {tolerance,rows,est};
 }
 throw Error('Original role budget sampling failed');
}
function subset(full,ix){const g={...full};for(const k of ['stations','front','back','widths','frontHeight','backDepth','sectionDirections'])g[k]=ix.map(j=>full[k][j]);return g}
const V2=read('new-hair-meshes-v2.json'),V2M=read('new-hair-meshes-v2-matched-diagnostic.json'),V3=read('new-hair-meshes-v3.json');
const r2=read('sheet-receipt-v2.json'),r2m=read('sheet-receipt-v2-matched-diagnostic.json'),r3=read('sheet-receipt-v3.json');
const x2=read('spatial-rails-v2.json').lock_spatial_rails,x3=read('spatial-rails-v3.json').lock_spatial_rails;
assert.equal(x2.length,33);assert.equal(x3.length,33);
const historicalStrict=read('matched-diagonal-check.json');
const oldG=x2.map(l=>make(A,l,false)),newG=x2.map(l=>make(B,l,false));assert.deepStrictEqual(oldG,newG);
const oldSel=select(A,oldG,x2),newSel=select(B,newG,x2);assert.deepStrictEqual(oldSel,newSel);assert.equal(oldSel.tolerance,r2.selectedToleranceM);
const G2M=x2.map(l=>make(B,l,true));const G3=x3.map(l=>make(B,l,true));const G3A=x3.map(l=>make(A,l,true));assert.deepStrictEqual(G3A,G3);
const S3=select(B,G3,x3);assert.deepStrictEqual(select(A,G3A,x3),S3);assert.equal(S3.tolerance,r3.selectedToleranceM);
const rows=[],iso=[];
function same(m,ref,g){assert.deepStrictEqual(m.P,ref.positions);assert.deepStrictEqual(m.F,ref.indices);assert.deepStrictEqual(m.railIndices,ref.railVertexIDs);assert.deepStrictEqual(g.stations,ref.railStations);assert.equal(m.signedVolume,ref.signedVolume);}
for(let i=0;i<33;i++){
 const l=x2[i],l3=x3[i],ref=V2[i],refM=V2M[i],ref3=V3[i];assert.equal(l.name,ref.name);assert.equal(l.name,refM.name);assert.equal(l3.name,ref3.name);assert.equal(l.name,l3.name);
 const o=subset(oldG[i],oldSel.rows[i].indices),n=subset(newG[i],newSel.rows[i].indices);
 const mo=A.closedPairedSheet(o),mn=B.closedPairedSheet(n);assert.deepStrictEqual(mo,mn);same(mn,ref,n);assert.equal(oldSel.rows[i].maxOriginalSampleDeviation,ref.adaptiveMaxDeviationM);
 const ix=ref.railStations.map(t=>G2M[i].stations.indexOf(t));assert.ok(ix.every(x=>x>=0));assert.deepStrictEqual(ix,oldSel.rows[i].indices);assert.deepStrictEqual(ref.railStations,refM.railStations);
 const g2m=subset(G2M[i],ix),m2fixed=B.closedPairedSheet(g2m,{matchedDiagonals:true});same(m2fixed,refM,g2m);
 // Pure software diagnostic: default vs optional on *identical* equal-u grid.
 // Not a new fit, role candidate or historical score replacement.
 const m2default=B.closedPairedSheet(g2m,{matchedDiagonals:false});assert.deepStrictEqual(m2default,A.closedPairedSheet(g2m));
 assert.deepStrictEqual(m2default.P,m2fixed.P);assert.deepStrictEqual(m2default.rings,m2fixed.rings);assert.deepStrictEqual(m2default.railIndices,m2fixed.railIndices);assert.equal(m2default.F.length,m2fixed.F.length);assert.notDeepStrictEqual(m2default.F,m2fixed.F);
 const g3=subset(G3[i],S3.rows[i].indices),m3=B.closedPairedSheet(g3,{matchedDiagonals:true});same(m3,ref3,g3);assert.equal(S3.rows[i].maxOriginalSampleDeviation,ref3.adaptiveMaxDeviationM);
 assert.ok(l.source_required_rows.every(k=>ix.includes(k))&&l3.source_required_rows.every(k=>S3.rows[i].indices.includes(k)));
 for(const m of [mn,m2fixed,m3])assert.ok(m.rings.every(r=>r.length===m.rings[0].length));
 assert.equal(mn.F.length,m2fixed.F.length);iso.push({name:l.name,positions:m2default.P,indices:m2default.F});
 rows.push({name:l.name,v2UnchangedDefaultNumericMesh:true,v2MatchedExactRoleLocalP_I_Rail_Volume:true,v2IdenticalLongitudinalStationIndices:true,v2EqualUDefaultAndMatchedSameP_Icount:true,v2EqualUMatchedDifferentFaceIndices:true,v2OldRows:ix.length,v2Triangles:mn.F.length,v2RequiredRows:l.source_required_rows.length,v3MatchedExactRoleLocalP_I_Rail_Volume:true,v3ActualRows:S3.rows[i].indices.length,v3RequiredRows:l3.source_required_rows.length,v3Triangles:m3.F.length});
}
const sum=k=>rows.reduce((s,r)=>s+r[k],0);
assert.equal(sum('v2OldRows'),r2.selectedRows);assert.equal(sum('v2OldRows'),r2m.selectedRows);assert.equal(sum('v2Triangles'),r2.sheetTriangles);assert.equal(sum('v2Triangles'),r2m.sheetTriangles);assert.equal(sum('v3Triangles'),r3.sheetTriangles);assert.equal(sum('v3ActualRows'),r3.selectedRows);
fs.writeFileSync(privateOut,JSON.stringify(iso));
const receipt={scope:'Exact prior Willow role source-assisted authored rail grids; controlled v2 original vs equal-u+matched diagnostic is same rails, same longitudinal selection and triangle budget, not same sampled P across unequal-u→equal-u. Additional equal-u default software diagnostic uses exact same P and count as matched, not role fit. V3 separate changed controls/sample selection. No modeling or source/held fitting, role unchanged.',beforeSHA:sha(before),afterSHA:sha(after),sourceHashes,all33OldDefaultExact:true,all33V2MatchedExact:true,all33V3MatchedExact:true,allSampleControlsAndRequiredRowsExact:true,v2SameLongitudinalRows:sum('v2OldRows'),v2SameTriangles:sum('v2Triangles'),v2EqualUSamePCountAndRailIDs:true,v2EqualUDifferentFaceIndices:true,v3LongitudinalRows:sum('v3ActualRows'),v3Triangles:sum('v3Triangles'),privateEqualUDefaultGeometrySHA:sha(privateOut),rows};
fs.writeFileSync(receiptOut,JSON.stringify(receipt,null,2)+'\n');console.log(JSON.stringify({...receipt,rows:undefined,sourceHashes:undefined},null,2));
