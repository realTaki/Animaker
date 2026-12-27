import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {refineFrontLockShape} from '../../reference/manju/front-lock-shape.mjs';
const [, ,oldPath,newPath]=process.argv;
if(!oldPath||!newPath)throw Error('Usage: check-front-lock-section-edit.mjs OLD_AUDIT NEW_AUDIT');
const A=JSON.parse(readFileSync(join(oldPath,'mesh-audit-input.json'))),B=JSON.parse(readFileSync(join(newPath,'mesh-audit-input.json')));
assert.deepEqual(A.names,B.names);assert.deepEqual(A.F,B.F);
for(const i of [41,42,43,44]){
 const vertices=A.P[i],indices=A.F[i].flat(),d={vertices,indices,around:12,stations:(vertices.length-2)/12-1};
 assert.deepEqual(Float32Array.from(refineFrontLockShape(d,A.names[i]).flat()),Float32Array.from(B.P[i].flat()));
 const wrong={...d,vertices:vertices.map(p=>p.slice())};wrong.vertices[0][0]+=.005;
 assert.throws(()=>refineFrontLockShape(wrong,A.names[i]),/frozen baseline/);
 const wrongIndex={...d,indices:indices.slice()};[wrongIndex.indices[0],wrongIndex.indices[1]]=[wrongIndex.indices[1],wrongIndex.indices[0]];
 assert.throws(()=>refineFrontLockShape(wrongIndex,A.names[i]),/frozen baseline/);
 console.log(A.names[i],'expected authored positions exact; wrong baseline positions and ordered triangles rejected');
}
