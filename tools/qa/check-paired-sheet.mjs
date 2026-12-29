/** Analytic API fixtures only. Real prior observed controls have separate native replay. */
import assert from 'node:assert/strict';
import {namedRailTable,commonRailStations,sampleNamedRail,pairedSheetGrid,closedPairedSheet,selectCommonSheetRows} from '../../base/model/paired-sheet.mjs';
const T=[0,.5,1];
const raw={
 a:[[0,[-1,0,0],'observed'],[.5,[-1,.5,0],'observed'],[1,[-1,1,0],'observed']],
 b:[[0,[0,0,0],'authored'],[.5,[0,.5,0],'authored'],[1,[0,1,0],'authored']],
 c:[[0,[1,0,0],'observed'],[.25,[1,.25,0],'observed'],[1,[1,1,0],'observed']],
 inferred:[[0,[0,0,0],'inferred'],[1,[0,1,0],'inferred']]
};
const t=namedRailTable(raw);let tests=0;
const check=(f)=>{f();tests++};
const options={stations:T,frontHeight:.15,backDepth:.07,sectionDirection:[0,0,1],maxDepthToWidth:.5,maxHeightSlope:1};
check(()=>assert.deepEqual(commonRailStations(t,['b','c']),[0,.25,.5,1]));
check(()=>assert.deepEqual(sampleNamedRail(t,'a',.25).point,[-1,.25,0]));
check(()=>assert.equal(sampleNamedRail(t,'a',.25).interpolated,true));
check(()=>assert.equal(sampleNamedRail(t,'a',.5).interpolated,false));
check(()=>assert.equal(sampleNamedRail(t,'inferred',.5).qualified,false));
check(()=>assert.equal(sampleNamedRail(t,'inferred',.5,{allowInferred:true}).qualified,true));
check(()=>assert.throws(()=>sampleNamedRail(t,'bad',.5)));
check(()=>assert.throws(()=>namedRailTable({a:[[0,[0,0,0],'unknown'],[1,[1,1,1],'authored']]})));
check(()=>assert.throws(()=>namedRailTable({a:[[0,[0,0,0],'observed'],[0,[1,1,1],'authored']]})));
check(()=>assert.throws(()=>namedRailTable({a:[[0,[NaN,0,0],'observed'],[1,[1,1,1],'authored']]})));
const g=pairedSheetGrid(t,{...options,left:'a',right:'b'}),h=pairedSheetGrid(t,{...options,left:'b',right:'c'});
check(()=>assert.deepEqual(g.front.map(r=>r.at(-1)),h.front.map(r=>r[0])));
check(()=>assert.deepEqual(g.back.map(r=>r.at(-1)),h.back.map(r=>r[0])));
check(()=>assert.equal(g.front[1][2][2],.15));
check(()=>assert.equal(g.back[1][2][2],-.07));
check(()=>assert.throws(()=>pairedSheetGrid(t,{...options,left:'a',right:'b',maxDepthToWidth:.1})));
check(()=>assert.throws(()=>pairedSheetGrid(t,{...options,left:'a',right:'b',frontHeight:[[0,0],[.5,.5],[1,0]],maxDepthToWidth:1,maxHeightSlope:.1})));
check(()=>assert.throws(()=>pairedSheetGrid(t,{...options,left:'a',right:'b',frontProfile:[[0,.1],[1,0]]})));
check(()=>assert.throws(()=>pairedSheetGrid(t,{...options,left:'a',right:'b',sectionDirection:[1,0,0]})));
const missing=namedRailTable({...raw,b:[[0,[0,0,0],'authored'],[.5,null,'unknown'],[1,[0,1,0],'authored']]});
const abstain=pairedSheetGrid(missing,{...options,left:'a',right:'b'});
check(()=>assert.equal(abstain.status,'unqualified'));
check(()=>assert.equal(abstain.missing.length,1));
check(()=>assert.throws(()=>closedPairedSheet(abstain)));
const m=closedPairedSheet(g);
check(()=>assert.equal(m.P.length,26));
check(()=>assert.equal(m.F.length,48));
check(()=>assert.ok(m.signedVolume>0));
function topology(m){
 const edges=new Map();for(const f of m.F)for(let j=0;j<3;j++){const a=f[j],b=f[(j+1)%3],key=[Math.min(a,b),Math.max(a,b)].join(',');const v=edges.get(key)??[];v.push(a<b);edges.set(key,v);}
 return {euler:m.P.length-edges.size+m.F.length,closed:[...edges.values()].every(v=>v.length===2&&v[0]!==v[1])};
}
check(()=>assert.deepEqual(topology(m),{euler:2,closed:true}));
// Optional matched-cell tessellation diagnostic (analytic API correctness).
const mm=closedPairedSheet(g,{matchedDiagonals:true});
check(()=>assert.deepEqual(closedPairedSheet(g,{matchedDiagonals:false}),m));
check(()=>assert.deepEqual(mm.P,m.P));
check(()=>assert.deepEqual(mm.rings,m.rings));
check(()=>assert.deepEqual(mm.railIndices,m.railIndices));
check(()=>assert.equal(mm.F.length,m.F.length));
check(()=>assert.deepEqual(topology(mm),{euler:2,closed:true}));
check(()=>assert.deepEqual(mm.F.slice(-16),m.F.slice(-16)));
check(()=>assert.notDeepEqual(mm.F,m.F));
// Same physical diagonal, indexed by physical u in both rings. Orientation
// may globally reverse to give outward signed volume, so check face sets.
const faceKey=f=>f.slice().sort((a,b)=>a-b).join(',');
const faces=new Set(mm.F.map(faceKey)),qn=g.frontU.length,W=2*qn-2,backIndex=(r,k)=>k===0?r[0]:k===qn-1?r[qn-1]:r[W-k];
for(let i=0;i<mm.rings.length-1;i++)for(let k=0;k<qn-1;k++){
 const a=mm.rings[i],b=mm.rings[i+1],f0=a[k],f1=a[k+1],f2=b[k],f3=b[k+1],b0=backIndex(a,k),b1=backIndex(a,k+1),b2=backIndex(b,k),b3=backIndex(b,k+1);
 check(()=>assert.ok([[f0,f1,f2],[f1,f3,f2],[b0,b2,b1],[b1,b2,b3]].every(f=>faces.has(faceKey(f)))));
}
const equalN=pairedSheetGrid(t,{...options,left:'a',right:'b',frontU:[0,.12,.5,.88,1],backU:[0,.2,.5,.8,1]});
const unequalN=pairedSheetGrid(t,{...options,left:'a',right:'b',frontU:[0,.2,.5,.8,1],backU:[0,.5,1]});
check(()=>assert.throws(()=>closedPairedSheet(equalN,{matchedDiagonals:true}),/exactly equal/));
check(()=>assert.throws(()=>closedPairedSheet(unequalN,{matchedDiagonals:true}),/exactly equal/));
check(()=>assert.deepEqual(topology(closedPairedSheet(equalN)),{euler:2,closed:true}));
check(()=>assert.deepEqual(topology(closedPairedSheet(unequalN)),{euler:2,closed:true}));
check(()=>assert.throws(()=>closedPairedSheet(g,{matchedDiagonals:'true'}),/must be boolean/));
const apex=namedRailTable({a:[[0,[-1,0,0],'authored'],[1,[0,1,0],'authored']],b:[[0,[1,0,0],'authored'],[1,[0,1,0],'authored']]});
const ap=pairedSheetGrid(apex,{left:'a',right:'b',stations:T,frontHeight:[[0,.1],[1,0]],backDepth:[[0,.05],[1,0]],outwardHint:[0,0,1]});
const am=closedPairedSheet(ap);
check(()=>assert.throws(()=>closedPairedSheet(ap,{matchedDiagonals:true}),/regular finite rings/));
check(()=>assert.equal(am.rings.at(-1).length,1));
check(()=>assert.equal(am.railIndices.left.at(-1),am.railIndices.right.at(-1)));
check(()=>assert.deepEqual(topology(am),{euler:2,closed:true}));
check(()=>assert.throws(()=>pairedSheetGrid(apex,{left:'a',right:'b',frontHeight:.1,backDepth:0,sectionDirection:[0,0,1]})));
check(()=>assert.throws(()=>closedPairedSheet(pairedSheetGrid(t,{left:'a',right:'b',sectionDirection:[0,0,1]}))));
const sd=selectCommonSheetRows([g,h],{tolerance:1e-12});
check(()=>assert.deepEqual(sd.indices,[0,2]));
check(()=>assert.ok(sd.maxOriginalSampleDeviation<1e-12));
check(()=>assert.deepEqual(selectCommonSheetRows([g,h],{tolerance:1e-12,required:[1]}).indices,[0,1,2]));
const bump=pairedSheetGrid(t,{...options,left:'a',right:'b',frontHeight:[[0,0],[.5,.16],[1,0]],maxHeightSlope:1});
check(()=>assert.deepEqual(selectCommonSheetRows([bump,h],{tolerance:.02}).indices,[0,1,2]));
check(()=>assert.throws(()=>selectCommonSheetRows([g,pairedSheetGrid(t,{...options,left:'b',right:'c',stations:[0,.25,1]})],{tolerance:.1})));
check(()=>assert.throws(()=>selectCommonSheetRows([g],{tolerance:.1,required:[9]})));
// Numeric API regression only: unequal across grids reproduce roundoff when
// the algebraic blend evaluates one identical decimal endpoint at any u.
const decimalRoot=[.1,1.23456789,-.005],decimalTip=[.1234567,2.9876543,.3333333];
const decimalRaw={a:[[0,decimalRoot,'authored'],[.5,[-.15,2,.02],'authored'],[1,decimalTip,'authored']],
 b:[[0,decimalRoot,'authored'],[.5,[.35,2,.02],'authored'],[1,decimalTip,'authored']]};
const decimalOpts={left:'a',right:'b',stations:T,frontU:[0,.19,.38,.62,.81,1],backU:[0,.28,.5,.72,1],
 frontHeight:[[0,0],[.5,.04],[1,0]],backDepth:[[0,0],[.5,.02],[1,0]],sectionDirection:[0,0,1]};
const dg=pairedSheetGrid(namedRailTable(decimalRaw),decimalOpts);
for(const [i,p] of [[0,decimalRoot],[2,decimalTip]]){
 check(()=>assert.deepEqual(dg.front[i],dg.front[i].map(()=>p)));
 check(()=>assert.deepEqual(dg.back[i],dg.back[i].map(()=>p)));
 check(()=>assert.equal(new Set([...dg.front[i],...dg.back[i]]).size,dg.frontU.length+dg.backU.length));
}
const dm=closedPairedSheet(dg);
check(()=>assert.deepEqual(dm.rings.map(r=>r.length),[1,9,1]));
check(()=>assert.deepEqual(topology(dm),{euler:2,closed:true}));
check(()=>assert.deepEqual(dm.P[dm.rings[0][0]],decimalRoot));
check(()=>assert.deepEqual(dm.P[dm.rings[2][0]],decimalTip));
check(()=>assert.throws(()=>pairedSheetGrid(namedRailTable(decimalRaw),{...decimalOpts,frontHeight:.001}),/Collapsed non-apex/));
const collapsedInterior={...decimalRaw,b:decimalRaw.a};
check(()=>assert.throws(()=>pairedSheetGrid(namedRailTable(collapsedInterior),{...decimalOpts,frontHeight:0,backDepth:0}),/Collapsed non-apex/));
const thin={...decimalRaw,b:[[0,[decimalRoot[0]+.0000001,...decimalRoot.slice(1)],'authored'],decimalRaw.b[1],decimalRaw.b[2]]};
const tg=pairedSheetGrid(namedRailTable(thin),{...decimalOpts,frontHeight:[[0,.00000002],[.5,.04],[1,0]]});
check(()=>assert.ok(tg.widths[0]>0&&tg.front[0].some(p=>p[0]!==tg.front[0][0][0])));
check(()=>assert.equal(closedPairedSheet(tg).rings[0].length,9));
console.log(JSON.stringify({analyticAPIAssertions:tests,scope:'analytic implementation diagnostics only; not a source or shape result'}));
