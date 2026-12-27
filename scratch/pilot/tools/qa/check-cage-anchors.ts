import assert from 'node:assert/strict';
import {levelOneControlPins,pinnedCageWeights} from '../../adapters/model/cage-anchors';
import {subdividePatch,type PatchPoint} from '../../adapters/model/subdivision-patch';
// A rectangular storage case (closed cube), not the character's head.
const points:PatchPoint[]=[[-1,-2,-3],[1,-2,-3],[1,2,-3],[-1,2,-3],[-1,-2,3],[1,-2,3],[1,2,3],[-1,2,3]];
const faces=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
const weights=pinnedCageWeights(8,faces,[0,0],[0,.25,.8]);
assert.deepEqual([...weights],[0,.25,.8,.25,.25,.8,1,.8]);assert.deepEqual([...pinnedCageWeights(8,faces,[],[0])],Array(8).fill(1));
const evaluate=(vs:PatchPoint[])=>subdividePatch({vertices:vs,faces},1).vertices;
const old=evaluate(points);
for(let j=0;j<old.length;j++){
 const real:number[]=[];for(let v=0;v<points.length;v++){
  const q=points.map(p=>[...p] as PatchPoint);q[v][1]+=.5;
  if(Math.abs(evaluate(q)[j][1]-old[j][1])>1e-12)real.push(v);
 }
 assert.deepEqual(levelOneControlPins(8,faces,[j]),real);
}
assert.throws(()=>pinnedCageWeights(8,faces,[24],[0,.3]));assert.throws(()=>pinnedCageWeights(8,faces,[],[0,.9,.3]));
assert.throws(()=>levelOneControlPins(8,faces,[100]));assert.throws(()=>pinnedCageWeights(8,[[0,0,2]],[],[0]));
assert.throws(()=>levelOneControlPins(8,faces.slice(0,-1),[0]),/closed/);
console.log('Reusable low-cage anchor support is identical to actual subdivision perturbations of all 26 case vertices.');
