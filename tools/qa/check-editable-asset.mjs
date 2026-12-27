import assert from 'node:assert/strict';import {packArray,unpackArray,sparseExactDelta,applySparseDelta,validateAssetTopology}from '../../base/neutral-study/editable-asset.mjs';
for(const a of [Float32Array.from([0,-0,1,.2,1e-20]),Float64Array.from([0,-0,1e20,Math.PI,1e-20]),Uint8Array.from([0,255]),Uint16Array.from([0,65535]),Uint32Array.from([0,4294967295])])assert.deepEqual(unpackArray(packArray(a)),a);
const a=Float64Array.from([0,-0,1e20,Math.PI,-1,1e-20]),b=Float64Array.from([-0,0,1e-20,1e-20,1,1e20]),d=sparseExactDelta(a,b);assert.deepEqual(applySparseDelta(a,d,1),b);assert.deepEqual(applySparseDelta(a,d,0),a);assert.deepEqual(unpackArray(d.exactRepairIndices),Uint32Array.from([2,3]));const x=Float32Array.from([0,-0,.5]),y=Float32Array.from([-0,0,-.25]);assert.deepEqual(applySparseDelta(x,sparseExactDelta(x,y)),y);
assert.deepEqual(validateAssetTopology({vertices:[[0,0,0],[1,0,0],[0,1,0]],faces:[[0,1,2]],labels:['a','b','c']}),{vertices:3,faces:1});
const invalid=[()=>unpackArray({kind:'f32',count:2,leBase64:'AAAAAA=='}),()=>packArray(Float32Array.from([NaN])),()=>packArray([1,2]),()=>unpackArray({kind:'unknown',count:0,leBase64:''}),()=>sparseExactDelta(a,Float64Array.from([1])),()=>sparseExactDelta(a,Float32Array.from(a)),()=>applySparseDelta(a,d,1.1),()=>applySparseDelta(a,d,-.2),()=>applySparseDelta(a,{...d,indices:packArray(Uint32Array.from([0,0,2,3,4,5]))}),()=>applySparseDelta(a,{...d,indices:packArray(Uint32Array.from([0,1,2,3,4,6]))}),()=>applySparseDelta(a,{...d,negativeZero:packArray(Uint32Array.from([1,8]))}),()=>validateAssetTopology({vertices:[[0,0,0],[1,0,0],[0,1,0]],faces:[[0,1,2]],labels:['a','a','b']}),()=>validateAssetTopology({vertices:[[0,0,0],[1,0,0],[0,1,0]],faces:[[0,1,1]],labels:['a','b','c']})];for(const f of invalid)assert.throws(f);console.log('editable typed array formats, numeric endpoint and signed-zero exact, 13 malformed inputs rejected');

const malformed=[
()=>validateAssetTopology({vertices:[],faces:[],labels:[]}),
()=>validateAssetTopology({vertices:Array(3),faces:[[0,1,2]],labels:['a','b','c']}),
()=>validateAssetTopology({vertices:[[0,0,0],[1,0,0],[0,1,0]],faces:[[0,1,2]],labels:['a',,'c']}),
()=>validateAssetTopology({vertices:[[0,,0],[1,0,0],[0,1,0]],faces:[[0,1,2]],labels:['a','b','c']}),
()=>validateAssetTopology({vertices:[[0,0,0],[1,0,0],[0,1,0]],faces:[[0,,2]],labels:['a','b','c']}),
()=>validateAssetTopology({vertices:[[0,0,0],[1,0,0],[0,1,0]],faces:Array(1),labels:['a','b','c']}),
()=>unpackArray({kind:'toString',count:0,leBase64:''}),
()=>unpackArray({kind:'f32',count:Number.MAX_SAFE_INTEGER+1,leBase64:''}),
()=>unpackArray({kind:'f64',count:Number.MAX_SAFE_INTEGER,leBase64:''}),
()=>unpackArray({kind:'u8',count:1,leBase64:'AA'}),
()=>unpackArray({kind:'u8',count:1,leBase64:'A A='}),
()=>unpackArray({kind:'u8',count:1,leBase64:'AB=='}),
()=>unpackArray({kind:'u8',count:2,leBase64:'AAB='}),
()=>unpackArray({kind:'u8',count:3,leBase64:'AAA='}),
()=>unpackArray(packArray(Uint8Array.from([0,1])),{maximumCount:1}),
()=>applySparseDelta(a,{...d,indices:{kind:'u32',count:1000000000,leBase64:''}}),
()=>applySparseDelta(a,{...d,delta:packArray(Float64Array.from([1]))}),
()=>applySparseDelta(a,{...d,negativeZero:{kind:'u32',count:1000000000,leBase64:''}}),
()=>applySparseDelta(a,{...d,exactRepairIndices:packArray(Uint32Array.from([0])),exactRepairValues:packArray(Float64Array.from([1]))}),
()=>applySparseDelta(a,{...d,exactRepairValues:packArray(Float64Array.from([3,4]))}),
()=>applySparseDelta(a,{...d,negativeZero:packArray(Uint32Array.from([2]))}),
()=>applySparseDelta(a,Object.create(d)),
()=>sparseExactDelta(Float64Array.from([-Number.MAX_VALUE]),Float64Array.from([Number.MAX_VALUE]))
];for(const f of malformed)assert.throws(f);console.log('all 23 new malformed dense-shape/base64/preallocation/exceptional-source/overflow cases reject');
// Deterministic broad finite exponent round trips; the checked encoded
// differs deliberately reject numerical delta overflow. No source data.
let z=0x1234abcd;const rand=()=>{z=(1664525*z+1013904223)>>>0;return z/4294967296;};let repairs=0,zeros=0;for(const A of [Float32Array,Float64Array])for(let i=0;i<40;i++){const range=A===Float32Array?38:280,vec=()=>A.from({length:128},(_,k)=>k%31===0?-0:(rand()<.5?-1:1)*Math.pow(10,(2*rand()-1)*range)*rand());const x=vec(),y=vec(),r=sparseExactDelta(x,y);assert.deepEqual(applySparseDelta(x,r,0),x);assert.deepEqual(applySparseDelta(x,r,1),y);assert(applySparseDelta(x,r,.4).every(Number.isFinite));repairs+=r.exactRepairIndices.count;zeros+=r.negativeZero.count;}console.log('80 wide-exponent true typed endpoint roundtrips',repairs,'exact-repair slots',zeros,'signed-zero slots');
