import assert from 'node:assert/strict';
import {geometryReceiptBytes,geometryReceipt,verifyGeometryReceipt} from '../../base/qa/geometry-receipt.mjs';
const records=[
 {name:'front',positions:[-1,0,0,1,0,0,0,1,0],indices:[0,1,2]},
 {name:'后',positions:new Float32Array([0,0,-0,.25,0,1,0,.5,0]),indices:new Uint16Array([0,2,1])}
];
const expected={protocol:'indexed-geometry-le-v1',meshCount:2,bytes:128,sha256:'866f16a9f251bdc3b70628ae4005cd03b64d1234ffda6aa12283246c789524b2'};
assert.deepEqual(await geometryReceipt(records),expected);verifyGeometryReceipt(expected,await geometryReceipt(records));
assert.notEqual((await geometryReceipt(records.slice().reverse())).sha256,expected.sha256);
assert.notEqual((await geometryReceipt([{...records[0],positions:[-1,0,-0,1,0,0,0,1,0]},records[1]])).sha256,expected.sha256);
assert.notEqual((await geometryReceipt([{...records[0],indices:[0,2,1]},records[1]])).sha256,expected.sha256);
assert.deepEqual(await geometryReceipt([{...records[0],positions:new Float64Array(records[0].positions)},records[1]]),expected);
for(const invalid of [[],[records[0],records[0]],[{...records[0],name:''}],[{...records[0],name:'\ud800'}],[{...records[0],positions:[0,1]}],[{...records[0],positions:[]}],[{...records[0],positions:[1e300,0,0]}],[{...records[0],positions:[NaN,0,0]}],[{...records[0],positions:['0',0,0]}],[{...records[0],indices:[0,1,3]}],[{...records[0],indices:[0,1,1.25]}],[{...records[0],indices:[0,-1,1]}],[{...records[0],indices:[]}]])assert.throws(()=>geometryReceiptBytes(invalid));
assert.throws(()=>verifyGeometryReceipt(expected,{...expected,sha256:'0'.repeat(64)}));
assert.throws(()=>verifyGeometryReceipt({...expected,meshCount:true},expected));
for(const impossible of [{meshCount:4294967296,bytes:1},{meshCount:2**53,bytes:2**52},{meshCount:2,bytes:1},{meshCount:3,bytes:110},{meshCount:1,bytes:0x100000000}]){const q={...expected,...impossible};assert.throws(()=>verifyGeometryReceipt(q,q));}
console.log('Geometry receipt v1: independent known digest, exact endian/name order/float signs and index bytes, 15 failing guards, mismatch rejected before capture.');
