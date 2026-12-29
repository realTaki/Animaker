/** Native input rows come from exact prior role GLBs; no generated model. */
import fs from 'node:fs';
import {makeRestWeightOwner,assignPairedBoundaryWeights} from '../../base/model/rest-weight-owner.mjs';
const input=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const same=(a,b)=>a.length===b.length&&Array.from(a).every((x,i)=>Object.is(x,b[i]));
const results=[];
for(const x of input.manju){
 const owner=makeRestWeightOwner({domain:x.domain,rows:x.owner});
 const target={domain:x.domain,positions:Float32Array.from(x.positions),joints:Uint16Array.from(x.joints),weights:Float32Array.from(x.weights)};
 // Each actual named seam physical row is exact, with explicit owner identity
 // and an independent coordinate-only check within the one certified owner.
 const r=assignPairedBoundaryWeights(target,owner,x.pairs);
 if(r.status!=='qualified')throw new Error(JSON.stringify(r));
 const q=assignPairedBoundaryWeights(target,owner,x.pairs.map(y=>({targetRow:y.targetRow,group:y.group})));
 if(q.status!=='qualified'||!same(r.joints,q.joints)||!same(r.weights,q.weights))throw new Error('Actual owner coordinate query differs from named row assignment');
 results.push({side:x.side,qualified:r.assignedRows,changedRows:r.changedRows,allCoordinateOnlyExact:true,allNamedExact:r.rows.every(y=>y.distance===0&&y.method==='explicit_exact_row'),joints:Array.from(r.joints),weights:Array.from(r.weights)});
}
const p=input.pilot,owner=makeRestWeightOwner({domain:p.domain,rows:p.rows});
let exact=0,groups=0;const seen=new Set();
for(const row of p.rows){
 const r=owner.query({domain:p.domain,group:row.group,point:row.point});
 if(r.status!=='qualified'||r.distance!==0||!same(r.joints,row.joints)||!same(r.weights,row.weights))throw new Error('Actual Pilot raw duplicate weight mismatch');
 exact++;
 const k=row.point.join(',');if(!seen.has(k)){seen.add(k);groups++;}
}
fs.writeFileSync(process.argv[3],JSON.stringify({manju:results,pilot:{exactNativeSlotQueries:exact,exactCoordinateGroups:groups,declaredOwnerRows:owner.ownerRows}}));
