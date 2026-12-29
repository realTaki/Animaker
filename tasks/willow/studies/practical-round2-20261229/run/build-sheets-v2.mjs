/** Consume the actual newly traced/lifted Willow paired rails with frozen canonical
 * namedRailTable/pairedSheetGrid/closedPairedSheet and measured adaptive reduction.
 * No previous groom P/F; no single head cap. Each lock separately editable.
 */
import fs from 'node:fs';
import crypto from 'node:crypto';
const {namedRailTable,pairedSheetGrid,closedPairedSheet,selectCommonSheetRows} = await import(process.env.ANIMAKE_REPO + '/base/model/paired-sheet.mjs');
const D=(process.env.ANIMAKE_WILLOW_ROUND2_WORK+'/run'),raw=fs.readFileSync(D+'/spatial-rails-v2.json');
const data=JSON.parse(raw),source=data.lock_spatial_rails;
const sRGB=x=>{x=Math.max(0,Math.min(255,x))/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4};
const clamp=(x,l,h)=>Math.max(l,Math.min(h,x)),mix=(a,b,t)=>a.map((x,i)=>x*(1-t)+b[i]*t);
const tick=performance.now();
const grids=[];
for(const l of source){
 let t=l.stations,table=namedRailTable({left:t.map((x,i)=>[x,l.left[i],'inferred']),right:t.map((x,i)=>[x,l.right[i],'inferred'])});
 const under=l.name.startsWith('Crown underlap |'); const major=l.name.startsWith('Rear |'); const frontU=under?[0,.25,.5,.75,1]:[0,.11,.28,.5,.72,.89,1],backU=major?[0,.25,.5,.75,1]:[0,.5,1];
 let prof=l.side==='rear'?[[0,0],[.11,.38],[.28,.92],[.5,1],[.72,.79],[.89,.36],[1,0]]:[[0,0],[.11,.38],[.28,.83],[.5,1],[.72,.86],[.89,.38],[1,0]];
 let g;
 try {
 g=pairedSheetGrid(table,{left:'left',right:'right',stations:t,frontU,backU,frontHeight:t.map((x,i)=>[x,l.frontHeight[i]]),backDepth:t.map((x,i)=>[x,l.backDepth[i]]),frontProfile:prof,backProfile:[[0,0],[.25,.72],[.5,1],[.75,.72],[1,0]],sectionDirection:t.map((x,i)=>[x,l.sectionDirections[i]]),allowInferred:true,maxDepthToWidth:.50});
 } catch(e) {console.error(l.name,e.message);throw e;}
 if(g.status!=='qualified')throw new Error('Not qualified: '+l.name);
 grids.push(g);
}
// One common deterministic physical sample deviation criterion; original measured control
// rows are preserved on each lock. These independently overlapping locks do not claim
// physically welded or G1 boundaries. If a shared rail is later used, use common subset.
let tol,selects,est;
for(const v of [.00055,.00070,.00085,.00100,.00125,.00150,.00185,.00225,.00275,.00325,.0040,.0048,.0056]){
 let sa=grids.map((g,i)=>selectCommonSheetRows([g],{tolerance:v,required:source[i].source_required_rows}));
 let total=sa.reduce((s,q,i)=>s+2*(grids[i].frontU.length+grids[i].backU.length-2)*q.indices.length,0);
 if(total<=12480){tol=v;selects=sa;est=total;break;}
}
if(!selects)throw new Error('Budget cannot preserve named measured stations');
let output=[];
for(let i=0;i<grids.length;i++){
 const full=grids[i],l=source[i],sel=selects[i],ix=sel.indices;
 let g={...full};for(const k of ['stations','front','back','widths','frontHeight','backDepth','sectionDirections'])g[k]=ix.map(j=>full[k][j]);
 const m=closedPairedSheet(g);
 const col=m.P.map(()=>[0,0,0]);const uv=m.P.map(()=>[0,0]);
 // Fixed source pigment with subtle soft ridge and edge groove. Not a view-dependent light.
 const sampleBase=l.base_pigment_rgb,shadow=[211,193,169],ink=[126,108,88],base=mix(sampleBase,shadow,.14),high=[255,248,226],uvals=[...g.frontU,...g.backU.slice(1,-1).reverse()];
 for(let row=0;row<m.rings.length;row++){
  const rowids=m.rings[row],t=g.stations[row],rootShade=.09*Math.exp(-t*8),tipShade=.07*Math.pow(t,2.5);
  if(rowids.length!==uvals.length)throw new Error('Unexpected collapsed station');
  for(let j=0;j<rowids.length;j++){
   const u=uvals[j],onRoof=j<g.frontU.length;
   const edge=Math.exp(-Math.min(u,1-u)*14);
   const groove=.44*Math.exp(-Math.min(u,1-u)*22) + .045*Math.exp(-(((u-.28)/.075)**2));
   let v=mix(base,shadow,clamp((onRoof?0.085:.38)+rootShade+tipShade,0,.65));v=mix(v,ink,clamp(groove,0,.48));
   const highlight=onRoof?.17*Math.exp(-(((u-.58)/.24)**2))*(.55+.45*Math.sin(t*Math.PI)):0;
   v=mix(v,high,highlight);col[rowids[j]]=v.map(sRGB);uv[rowids[j]]=[u,t];
  }
 }
 // Finite physical cap centers. End colors come from corresponding ring average.
 const used=new Set(m.rings.flat());
 for(let j=0;j<m.P.length;j++)if(!used.has(j)){
  let rr=(j===m.P.length-2)?m.rings[0]:m.rings.at(-1);
  col[j]=rr.reduce((a,k)=>a.map((x,c)=>x+col[k][c]/rr.length),[0,0,0]);uv[j]=[.5,j===m.P.length-2?0:1];
 }
 output.push({name:l.name,source:l.source,side:l.side,layer:l.layer,positions:m.P,indices:m.F,uv,colors:col,sourceGuideRows:l.source_guide_rows,adaptiveRows:ix.length,originalRows:full.stations.length,adaptiveMaxDeviationM:sel.maxOriginalSampleDeviation,depthOnlySmoothingMaxM:l.depth_only_smoothing_max_m,physicalRoofMinMaxM:[Math.min(...g.frontHeight),Math.max(...g.frontHeight)],physicalBackMinMaxM:[Math.min(...g.backDepth),Math.max(...g.backDepth)],signedVolume:m.signedVolume,sourcePigmentRGB:sampleBase,pigmentShadowActualSourceRGB:shadow,pigmentInkActualSourceRGB:ink,primaryPartitionMaxPx:l.source_primary_rail_partition_max_px,layerOrderMaxPushM:l.layer_order_max_push_m,sourcePigmentSamples:l.qualified_sample_count,railStations:g.stations,railVertexIDs:m.railIndices});
}
const T=output.reduce((n,x)=>n+x.indices.length,0);if(T>12480||T!==est)throw new Error('Unexpected T '+T+' expected '+est);
const receipt={scope:'Named independent closed paired physical sheets, source-derived projected primary rails, explicit inferred depth, actual scalp/body support, static source pigment, measured row selection; no claim of contact-free assembly.',meshCount:output.length,sheetTriangles:T,fullRoleTriangles:47520+T,originalSourceControlRows:output.reduce((s,x)=>s+x.sourceGuideRows,0),denseRows:output.reduce((s,x)=>s+x.originalRows,0),selectedRows:output.reduce((s,x)=>s+x.adaptiveRows,0),selectedToleranceM:tol,maxSampledDeviationM:Math.max(...output.map(x=>x.adaptiveMaxDeviationM)),strictRecency:{sourceSHA:crypto.createHash('sha256').update(raw).digest('hex')},elapsedSeconds:(performance.now()-tick)/1000,perLock:output.map(({positions,indices,uv,colors,railStations,railVertexIDs,...x})=>({...x,triangles:indices.length,vertices:positions.length}))};
fs.writeFileSync(D+'/new-hair-meshes-v2.json',JSON.stringify(output));fs.writeFileSync(D+'/sheet-receipt-v2.json',JSON.stringify(receipt,null,2));console.log(JSON.stringify({...receipt,perLock:undefined},null,2));
