import assert from "node:assert/strict";
import {ribbonAtlas} from "../../base/drawing/ribbon-atlas";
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


// Independent neutral 4-by-4 lattice: the two legal diagonals, a mixture,
// and globally reversed winding must preserve complete cell coverage.
const W=4,cr:number[]=[],rh:number[]=[];
for(let y=0;y<W;y++)for(let x=0;x<W;x++){cr.push(x);rh.push(W-1-y);}
function lattice(mode:'standard'|'alternate'|'mixed'){
 const f:number[]=[];for(let y=0;y<W-1;y++)for(let x=0;x<W-1;x++){
  const a=y*W+x,b=a+1,c=a+W,d=c+1;
  f.push(...(mode==='alternate'||(mode==='mixed'&&(x+y)%2===1)?[a,c,d,a,d,b]:[a,c,b,b,c,d]));
 }return f;
}
const plain=lattice('standard'),alt=lattice('alternate'),mixed=lattice('mixed'),reversed=plain.flatMap((_,i)=>i%3===0?[plain[i],plain[i+2],plain[i+1]]:[]);
const chart=(ids:number[])=>ribbonAtlas(ids,cr,rh,{size:128,padding:5,solid:()=>false,sizeFor:()=>[24,32]});
for(const [name,ids]of Object.entries({plain,alt,mixed,reversed})){
 const q=chart(ids);assert.equal(q.tiles.length,1);assert.equal(q.tiles[0].triangles.length,18);assert.deepEqual([...q.uv],[...chart(plain).uv],name);
}
const center=24;
const replace=(f:number[],at:number,n:number,a:number[])=>[...f.slice(0,at),...a,...f.slice(at+n)];
const cases={
 duplicate:[...plain,...plain.slice(center,center+3)],
 missingSquare:replace(plain,center,6,[]),
 missingTriangle:replace(plain,center,3,[]),
 wrongDiagonal:replace(plain,center,6,[5,9,6,5,9,10]),
 crossColumn:replace(plain,center,3,[4,9,6]),
 doubleDiagonal:[...plain,5,9,10,5,10,6],
 outOfRange:replace(plain,center,1,[16]),
 nonRectangular:plain.filter((_,i)=>i>=6),
 localReverse:replace(plain,center,3,[5,6,9])
};
for(const [name,ids]of Object.entries(cases))assert.throws(()=>chart(ids),undefined,name);
console.log('Neutral atlas: four exact-coverage valid lattices, nine invalid lattices rejected');
