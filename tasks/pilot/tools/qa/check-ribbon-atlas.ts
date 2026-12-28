import assert from "node:assert/strict";
import {ribbonAtlas} from "../../../../base/drawing/ribbon-atlas";
const f=[0,2,1,1,2,3,2,4,3,3,4,5],c=[-.66,1,-.66,1,-.66,1],h=[4,3,2,2,0,0],opt={size:128,padding:4,solid:()=>false,sizeFor:()=>[15,32] as [number,number]};
const m=ribbonAtlas(f,c,h,opt);
assert.equal(m.tiles.length,1);assert.equal(m.uv[0],m.uv[4]);assert.ok(m.uv[3]<m.uv[7]&&m.uv[7]<m.uv[11]);
const two=ribbonAtlas([...f,...f.map(i=>i+6)],c.concat(c),h.concat(h),opt);
assert.ok(two.uv[12]-two.uv[0]>15/128);
assert.throws(()=>ribbonAtlas(f,c,[0,3,2,2,0,0],opt),/Ambiguous/);
assert.throws(()=>ribbonAtlas(f,c,[3,0,2,2,0,4],opt),/Folded|Nonadjacent/);
assert.throws(()=>ribbonAtlas(f.slice(0,-3),c,h,opt));
assert.throws(()=>ribbonAtlas(f.concat(f.slice(0,3)),c,h,opt),/Duplicate/);
assert.throws(()=>ribbonAtlas(f,c,h,{...opt,sizeFor:()=>[0,9]}));
const flat=ribbonAtlas(f,c,h,{...opt,solid:()=>true});assert.equal(new Set(flat.uv).size,1);
console.log('Ribbon atlas: two independent grids, shared/hidden swatch, invalid or folded charts rejected');

// A non-Pilot glTF confirms that packing retains previous accessor data
// and must never silently discard an artist's varying vertex color.
import {readDoc,addRibbonMap} from "../portable/ribbon-glb";
import {paintPNG} from "../portable/embed-glb-pigment";
const pixels=paintPNG(16,[0,0,1,1],(x,y)=>[x,y,0]);
const twoByThree=Float32Array.from([0,1,0, .4,1,0, 0,.6,0, .5,.5,0, 0,0,0, .6,.1,0]);
function asset(varying:boolean){
 const color=Float32Array.from({length:24},(_,i)=>i%4===3?1:varying&&i===9?.3:.4);
 const src=Buffer.concat([Buffer.from(twoByThree.buffer),Buffer.from(color.buffer)]);
 const g={asset:{version:'2.0'},scene:0,scenes:[{nodes:[0]}],nodes:[{name:'Another example',mesh:0}],meshes:[{primitives:[{material:0,attributes:{POSITION:0,COLOR_0:1}}]}],materials:[{pbrMetallicRoughness:{roughnessFactor:.9}}],buffers:[{byteLength:src.length}],bufferViews:[{buffer:0,byteOffset:0,byteLength:twoByThree.byteLength},{buffer:0,byteOffset:twoByThree.byteLength,byteLength:color.byteLength}],accessors:[{bufferView:0,type:'VEC3',componentType:5126,count:6},{bufferView:1,type:'VEC4',componentType:5126,count:6}]};
 const j=Buffer.from(JSON.stringify(g)),p=(4-j.length%4)%4,h=Buffer.alloc(20),bh=Buffer.alloc(8);h.write('glTF');h.writeUInt32LE(2,4);h.writeUInt32LE(28+j.length+p+src.length,8);h.writeUInt32LE(j.length+p,12);h.write('JSON',16);bh.writeUInt32LE(src.length);bh.write('BIN',4);return Buffer.concat([h,j,Buffer.alloc(p,32),bh,src]);
}
const pick=(g:any)=>g.meshes[0].primitives[0],old=asset(false),withMap=addRibbonMap(old,pick,m.uv,pixels,'Other ribbon');
const oldD=readDoc(old),newD=readDoc(withMap);assert(oldD.b.equals(newD.b.subarray(0,oldD.b.length)));
assert.deepEqual(oldD.g.nodes,newD.g.nodes);assert.deepEqual([...newD.values(pick(newD.g).attributes.TEXCOORD_1)],[...m.uv]);
assert.equal(newD.g.materials[pick(newD.g).material].pbrMetallicRoughness.baseColorTexture.texCoord,1);
assert.throws(()=>addRibbonMap(asset(true),pick,m.uv,pixels,'Other'),/non-uniform/);
assert.throws(()=>addRibbonMap(withMap,pick,m.uv,pixels,'Other'),/unused/);
assert.throws(()=>addRibbonMap(old,pick,new Float32Array([NaN,0]),pixels,'Other'),/Invalid/);
assert.throws(()=>readDoc(old.subarray(0,-4)),/GLB/);
console.log('Portable ribbon GLB: default material retained, unrelated bytes exact, painted/color/slot/size errors handled');
