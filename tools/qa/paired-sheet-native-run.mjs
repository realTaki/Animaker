/** Read-only actual previous observation-derived controls; no native target P/I. */
import fs from 'node:fs';
import {namedRailTable,pairedSheetGrid,closedPairedSheet,selectCommonSheetRows} from '../../base/model/paired-sheet.mjs';
const input=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const up=(i)=>i===0?[1,0,0]:[0,0,1];
const rows=[];
function shifted(q,axis,sign,side,ridge=false){
  const p=q.slice(0,3),minor=axis===0?2:0;
  if(!ridge)p[axis]+=side*q[axis===0?3:4];
  p[minor]+=sign*q[axis===0?4:3]*(ridge?1:-1);
  return p;
}
function makeRaw(q,axis,sign){
  const ts=q.map((_,i)=>i/(q.length-1)),raw={};
  for(const [n,side,ridge]of [['right',1,false],['left',-1,false],['ridge',0,true]]){
    raw[n]=q.map((x,i)=>[ts[i],shifted(x,axis,sign,side,ridge),'inferred']);
  }
  return {raw,ts};
}
function subsetGrid(g,idx){
  const out={...g};
  for(const key of ['stations','front','back','widths','frontHeight','backDepth','sectionDirections'])out[key]=idx.map(i=>g[key][i]);
  out.railSamples={left:idx.map(i=>g.railSamples.left[i]),right:idx.map(i=>g.railSamples.right[i])};
  return out;
}
for(const x of input.locks){
  const Q=x.controls,axis=x.axis,sign=x.sign,minor=axis===0?2:0,d=Q.map(q=>q[axis===0?4:3]);
  const {raw,ts}=makeRaw(Q,axis,sign),table=namedRailTable(raw);
  const direction=up(minor).map(z=>z*sign),fU=[0,.2,.5,.8,1],fp=fU.map((u,i)=>[u,[0,.75,1,.75,0][i]]);
  const H=ts.map((t,i)=>[t,2*d[i]]);
  const opts={left:'right',right:'left',stations:ts,frontU:fU,backU:fU,
    frontProfile:fp,frontHeight:H,backDepth:0,sectionDirection:direction,allowInferred:true,
    maxDepthToWidth:1.001*Math.max(...Q.map(q=>q[axis===0?4:3]/q[axis===0?3:4]))};
  const g=pairedSheetGrid(table,opts);
  const full=closedPairedSheet(g,{capCenters:{root:Q[0].slice(0,3),tip:Q.at(-1).slice(0,3)}});
  const halfH=ts.map((t,i)=>[t,.7*d[i]]);
  const A={left:'right',right:'ridge',stations:ts,frontU:[0,.4,1],backU:[0,.4,1],
    frontProfile:[[0,0],[.4,1],[1,0]],frontHeight:halfH,backDepth:0,sectionDirection:direction,allowInferred:true};
  const B={left:'ridge',right:'left',stations:ts,frontU:[0,.6,1],backU:[0,.6,1],
    frontProfile:[[0,0],[.6,1],[1,0]],frontHeight:halfH,backDepth:0,sectionDirection:direction,allowInferred:true};
  const ga=pairedSheetGrid(table,A),gb=pairedSheetGrid(table,B);
  const shared=ga.front.map((a,i)=>equal(a.at(-1),gb.front[i][0])).every(Boolean);
  if(!shared)throw Error('Shared source-derived ridge mismatch');
  const halfRows=ga.front.map((a,i)=>[...a,...gb.front[i].slice(1)]);
  const raw2=JSON.parse(JSON.stringify(raw));const edit=8;
  raw2.ridge[edit][1]=raw2.ridge[edit][1].map((v,j)=>v+.001*direction[j]);raw2.ridge[edit][2]='authored';
  const ta=namedRailTable(raw2),ha=pairedSheetGrid(ta,A),hb=pairedSheetGrid(ta,B);
  const pairedAfter=ha.front.every((r,i)=>equal(r.at(-1),hb.front[i][0]));
  const outerExact=ha.front.every((r,i)=>equal(r[0],ga.front[i][0]))&&hb.front.every((r,i)=>equal(r.at(-1),gb.front[i].at(-1)));
  const changed=ha.front.map((r,i)=>equal(r.at(-1),ga.front[i].at(-1))?0:1).reduce((s,v)=>s+v,0);
  const editMagnitude=Math.hypot(...ha.front[edit].at(-1).map((v,j)=>v-ga.front[edit].at(-1)[j]));
  if(!pairedAfter||!outerExact||changed!==1||Math.abs(editMagnitude-.001)>1e-12)throw Error('Shared local edit failure');
  const selection=selectCommonSheetRows([g,ga,gb],{tolerance:.00035,required:[8]});
  const reduced=closedPairedSheet(subsetGrid(g,selection.indices),{capCenters:{root:Q[0].slice(0,3),tip:Q.at(-1).slice(0,3)}});
  // Actual source-derived prior missing depth remains distinct from explicit inference.
  const unknown=JSON.parse(JSON.stringify(raw));unknown.right[8]=[ts[8],null,'unknown'];
  const report=pairedSheetGrid(namedRailTable(unknown),opts);
  if(report.status!=='unqualified'||!report.missing.length)throw Error('Unknown source support silently filled');
  rows.push({name:x.name,full,reduced,fullFront:g.front,splitFront:halfRows,edit:{sharedBefore:shared,sharedAfter:pairedAfter,outerRailsExact:outerExact,
    changedSharedStations:changed,editPhysicalM:editMagnitude},adaptive:selection,unknownDepthAbstains:true});
}
fs.writeFileSync(process.argv[3],JSON.stringify({scope:'actual observed prior controls, not source vertices; independent paired rails; prior B art/held negative',locks:rows}));
