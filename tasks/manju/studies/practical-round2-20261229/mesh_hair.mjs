/** Actual Manju authoring adapter: canonical named paired rails and shared row
 * simplification exact 09860945; no hidden depth estimation in geometry utility. */
import fs from 'node:fs';
const {namedRailTable,pairedSheetGrid,closedPairedSheet,selectCommonSheetRows} = await import(process.env.ANIMAKE_REPO + '/base/model/paired-sheet.mjs');
const root=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));const results=[];
for (const l of root.locks){
 const t=l.stations;const names=[l.name+'.left',l.name+'.right'];
 const data=Object.fromEntries(names.map((n,j)=>[n,t.map((s,i)=>[s,j?l.railRight[i]:l.railLeft[i],'inferred'])]));
 const tab=namedRailTable(data);
 const options={left:names[0],right:names[1],stations:t,
  frontU:[0,.19,.38,.62,.81,1],backU:[0,.28,.50,.72,1],
  frontHeight:t.map((s,i)=>[s,l.frontHeight[i]]),backDepth:t.map((s,i)=>[s,l.backDepth[i]]),
  outwardHint:t.map((s,i)=>[s,l.normalHints[i]]),maxDepthToWidth:.46,allowInferred:true};
 try{
  const dense=pairedSheetGrid(tab,options);
  const choose=selectCommonSheetRows([dense],{tolerance:.00075,required:l.crownRequired});
  const ids=choose.indices??choose.keptIndices??choose.rows;
  if(!Array.isArray(ids))throw Error('Unknown adaptive selection '+JSON.stringify(choose));
  const sel=ids.map(i=>t[i]);const grid=pairedSheetGrid(tab,{...options,stations:sel});
  // Canonical roof evaluator algebraic mix at decimal shared apex can
  // differ by one ULP. Restore exact explicitly authored zero-width apex
  // only (not a fit change or concealment of a nonzero ring).
  for(const i of [0,sel.length-1])if(grid.widths[i]===0){
   const a=grid.front[i][0].slice();
   grid.front[i]=grid.front[i].map(()=>a.slice());grid.back[i]=grid.back[i].map(()=>a.slice());
  }
  const mesh=closedPairedSheet(grid);
  results.push({name:l.name,category:l.category,mesh,gridRows:sel,selectedIndices:ids,originalRows:t.length,selection:choose,rootStationCount:l.commonCrownCount??l.crownRequired.length,requiredStationCount:l.crownRequired.length});
  console.log(l.name,'rows',t.length,'->',sel.length,'T',mesh.F.length);
 }catch(e){console.error(l.name,String(e));throw e}
}
fs.writeFileSync(process.argv[3],JSON.stringify({results,sourceRailCount:root.locks.length,sourceSharedRailMaxDifferenceM:root.commonCrownRailMaxDifferenceM},null,2)+'\n');
