/** Consume the actual newly traced/lifted Willow paired rails with frozen canonical
 * namedRailTable/pairedSheetGrid/closedPairedSheet and measured adaptive reduction.
 * No previous groom P/F; no single head cap. Each lock separately editable.
 */
import fs from 'node:fs';
import crypto from 'node:crypto';
import {namedRailTable,pairedSheetGrid,closedPairedSheet,selectCommonSheetRows} from '../frozen-kit/base/model/paired-sheet.mjs';
const D=(process.env.ANIMAKE_WILLOW_ROUND2_WORK+'/run'),diagnostic=process.argv.includes('--matched-v2-diagnostic'),suffix=diagnostic?'v2-matched-diagnostic':'v5b',raw=fs.readFileSync(D+'/spatial-rails-'+(diagnostic?'v2':'v5b')+'.json');
const data=JSON.parse(raw),source=data.lock_spatial_rails;
const sRGB=x=>{x=Math.max(0,Math.min(255,x))/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4};
const clamp=(x,l,h)=>Math.max(l,Math.min(h,x)),mix=(a,b,t)=>a.map((x,i)=>x*(1-t)+b[i]*t);
const tick=performance.now();
const grids=[];
for(const l of source){
 let t=l.stations,table=namedRailTable({left:t.map((x,i)=>[x,l.left[i],'inferred']),right:t.map((x,i)=>[x,l.right[i],'inferred'])});
 const under=l.name.startsWith('Crown underlap |'); const major=l.name.startsWith('Rear |'); const frontU=under?[0,.30,.70,1]:major?[0,.15,.40,.60,.85,1]:[0,.18,.5,.82,1],backU=frontU.slice();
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
if(diagnostic){
 const old=JSON.parse(fs.readFileSync(D+'/new-hair-meshes-v2.json'));
 selects=grids.map((g,i)=>{
  const ix=old[i].railStations.map(x=>g.stations.findIndex(t=>t===x));
  if(ix.some(j=>j<0))throw new Error('Exact prior station missing');
  return {indices:ix,stations:old[i].railStations,maxOriginalSampleDeviation:null,tolerance:null};
 });
 est=selects.reduce((n,q,i)=>n+2*(grids[i].frontU.length+grids[i].backU.length-2)*q.indices.length,0);
 tol=null;
}
if(!diagnostic){
 // The physical witness repair was applied to the exact V4c ring roster.
 // Preserve that roster, allowing only added rows for actual sampled
 // deviation if necessary and within the existing whole-role 60k budget.
 const old=JSON.parse(fs.readFileSync(D+'/new-hair-meshes-v4c.json'));
 const fixed=grids.map((g,i)=>{
  if(old[i].name!==source[i].name)throw new Error('source lock roster mismatch');
  const ix=old[i].railStations.map(x=>g.stations.findIndex(t=>t===x));
  if(ix.some(j=>j<0))throw new Error('Exact prior station missing');
  return ix;
 });
 // Keep prior rows, report actual original-point straight interpolation.
 const required=fixed.map((ix,i)=>[...new Set([...ix,...source[i].source_required_rows])]);
 for(const v of [.00225,.00240,.00255,.00275,.0030,.00325,.0036]){
  const sa=grids.map((g,i)=>selectCommonSheetRows([g],{tolerance:v,required:required[i]}));
  const total=sa.reduce((n,q,i)=>n+2*(grids[i].frontU.length+grids[i].backU.length-2)*q.indices.length,0);
  if(total<=12480){selects=sa;tol=v;est=total;break;}
 }
 if(selects.some((q,i)=>fixed[i].some(j=>!q.indices.includes(j))))throw new Error('Prior physical station lost');
}
function pairedMatch(m,g){
 const n=g.frontU.length,W=2*n-2;
 if(g.backU.length!==n||!g.frontU.every((x,i)=>x===g.backU[i]))throw new Error('Matched u missing');
 const q=m.rings;if(q.some(r=>r.length!==W))throw new Error('Regular ring expected');
 const sides=(q.length-1)*W*2,front0=[q[0][0],q[0][1],q[1][0]];
 const flip=m.F[0][1]!==front0[1];let F=[];
 const front=(r,k)=>r[k], back=(r,k)=>k===0?r[0]:k===n-1?r[n-1]:r[W-k];
 for(let i=0;i<q.length-1;i++)for(let k=0;k<n-1;k++){
  const a=q[i],b=q[i+1],f0=front(a,k),f1=front(a,k+1),f2=front(b,k),f3=front(b,k+1);
  const b0=back(a,k),b1=back(a,k+1),b2=back(b,k),b3=back(b,k+1);
  // Same physical cell diagonal (end of prior row to start of next row),
  // opposite winding on the reverse sheet. No independent longitudinal diagonals.
  F.push([f0,f1,f2],[f1,f3,f2],[b0,b2,b1],[b1,b2,b3]);
 }
 if(flip)F=F.map(([a,b,c])=>[a,c,b]);
 F.push(...m.F.slice(sides));
 const edges=new Map();let v=0;
 const sub=(a,b)=>a.map((x,i)=>x-b[i]),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),origin=m.P[0];
 for(const f of F){
  for(let j=0;j<3;j++){let a=f[j],b=f[(j+1)%3],k=Math.min(a,b)+','+Math.max(a,b),e=edges.get(k)||[0,0];e[0]++;e[1]+=a<b?1:-1;edges.set(k,e);}
  const [a,b,c]=f.map(i=>sub(m.P[i],origin));let area=Math.hypot(...cross(sub(b,a),sub(c,a)));if(!(area>1e-16))throw new Error('Degenerate matched face');v+=dot(a,cross(b,c))/6;
 }
 if(F.length!==m.F.length||[...edges.values()].some(e=>e[0]!==2||e[1]!==0)||!(v>0))throw new Error('Invalid matched oriented closed topology');
 return {...m,F,signedVolume:v,matchedDiagonal:true};
}

let output=[];
for(let i=0;i<grids.length;i++){
 const full=grids[i],l=source[i],sel=selects[i],ix=sel.indices;
 let g={...full};for(const k of ['stations','front','back','widths','frontHeight','backDepth','sectionDirections'])g[k]=ix.map(j=>full[k][j]);
 const m=pairedMatch(closedPairedSheet(g),g);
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
 output.push({name:l.name,source:l.source,side:l.side,layer:l.layer,positions:m.P,indices:m.F,uv,colors:col,sourceGuideRows:l.source_guide_rows,adaptiveRows:ix.length,originalRows:full.stations.length,adaptiveMaxDeviationM:sel.maxOriginalSampleDeviation,matchedOppositeWindingDiagonal:true,depthOnlySmoothingMaxM:l.depth_only_smoothing_max_m,physicalRoofMinMaxM:[Math.min(...g.frontHeight),Math.max(...g.frontHeight)],physicalBackMinMaxM:[Math.min(...g.backDepth),Math.max(...g.backDepth)],signedVolume:m.signedVolume,sourcePigmentRGB:sampleBase,pigmentShadowActualSourceRGB:shadow,pigmentInkActualSourceRGB:ink,primaryPartitionMaxPx:l.source_primary_rail_partition_max_px,layerOrderMaxPushM:l.layer_order_max_push_m,sourcePigmentSamples:l.qualified_sample_count,railStations:g.stations,railVertexIDs:m.railIndices});
}
const T=output.reduce((n,x)=>n+x.indices.length,0);if(T>12480||T!==est)throw new Error('Unexpected T '+T+' expected '+est);
const receipt={scope:'Named independent closed paired physical sheets, source-derived projected primary rails, explicit inferred depth, actual scalp/body support, static source pigment, measured row selection; no claim of contact-free assembly.',meshCount:output.length,sheetTriangles:T,fullRoleTriangles:47520+T,originalSourceControlRows:output.reduce((s,x)=>s+x.sourceGuideRows,0),denseRows:output.reduce((s,x)=>s+x.originalRows,0),selectedRows:output.reduce((s,x)=>s+x.adaptiveRows,0),selectedToleranceM:tol,maxSampledDeviationM:diagnostic?null:Math.max(...output.map(x=>x.adaptiveMaxDeviationM)),matchedUAndDiagonal:true,diagnosticSameV2LongitudinalRoster:diagnostic,strictRecency:{sourceSHA:crypto.createHash('sha256').update(raw).digest('hex')},elapsedSeconds:(performance.now()-tick)/1000,perLock:output.map(({positions,indices,uv,colors,railStations,railVertexIDs,...x})=>({...x,triangles:indices.length,vertices:positions.length}))};
fs.writeFileSync(D+'/new-hair-meshes-'+suffix+'.json',JSON.stringify(output));fs.writeFileSync(D+'/sheet-receipt-'+suffix+'.json',JSON.stringify(receipt,null,2));console.log(JSON.stringify({...receipt,perLock:undefined},null,2));
