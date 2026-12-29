import assert from 'node:assert/strict';
import {truncatedPowerBasis,tensorHingePoint} from '../../base/model/crease-profile.mjs';
import {readFileSync} from 'node:fs';
let n=0;const check=(v,msg)=>{assert(v,msg);n++;};
const near=(a,b,eps=1e-12)=>Math.abs(a-b)<=eps;
const h={degree:2,hinges:[{knot:.5,power:1},{knot:5/6,power:1}]};
const K=truncatedPowerBasis(.75,h);
check(K.length===5);check(near(K[0],1)&&near(K[1],.75)&&near(K[2],.5625)&&near(K[3],.25)&&K[4]===0);
check(truncatedPowerBasis(.5,h)[3]===0);
check(near((truncatedPowerBasis(.5+1e-6,h)[3]-truncatedPowerBasis(.5,h)[3])/1e-6,1,1e-8));
check(truncatedPowerBasis(.5-1e-6,h)[3]===0);
for(const invalid of [-.2,1.1,NaN,Infinity]){assert.throws(()=>truncatedPowerBasis(invalid,h),RangeError);n++;}
for(const spec of [{degree:-1},{degree:.5},{hinges:[{knot:0,power:1}]},{hinges:[{knot:1,power:1}]},{hinges:[{knot:.7,power:0}]},{hinges:[{knot:.8,power:1},{knot:.7,power:1}]}]){assert.throws(()=>truncatedPowerBasis(.5,spec),RangeError);n++;}
for(const a of [[],[[[0,0]]],Array.from({length:5},(_,i)=>Array.from({length:i===2?2:1},()=>[0,0]))]){assert.throws(()=>tensorHingePoint(a,.5,.5,h),RangeError);n++;}
const control=[[[1,2],[3,4]],[[.2,.4],[.6,.8]],[[0,0],[0,0]],[[0,0],[0,0]],[[0,0],[0,0]]];
const t=tensorHingePoint(control,.25,.5,h);
check(near(t[0],1.65)&&near(t[1],2.75),String(t));
const evidence={actual_source_candidate_replays:[]};
if(process.argv[2]){
  const q=JSON.parse(readFileSync(process.argv[2],'utf8'));
  for(const r of q.cases){
    let max=0;
    for(let j=0;j<r.rows;j++)for(let i=0;i<r.cols;i++){
      const a=tensorHingePoint(r.control,i/(r.cols-1),j/(r.rows-1),r.spec),b=r.actual_vertices[j*r.cols+i];
      check(a.length===b.length);
      max=Math.max(max,...a.map((x,k)=>Math.abs(x-b[k])));
    }
    check(max<=1e-12,r.case+' shape parity');
    evidence.actual_source_candidate_replays.push({case:r.case,actual_fitted_coefficient_sha256:r.coefficient_sha256,actual_candidate_mesh_sha256:r.mesh_sha256,vertices:r.rows*r.cols,max_abs_coordinate_error_normalized:max});
  }
}
console.log(JSON.stringify({status:'PASS',assertions:n,...evidence},null,2));
