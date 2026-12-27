import assert from 'node:assert/strict';
import {Vector3,PlaneGeometry,Float32BufferAttribute,Uint16BufferAttribute} from 'three';
import {anatomicalOpening} from '../../base/model/anatomical-opening';
import {subdividePatch,type Patch} from '../../base/model/subdivision-patch';
// Invented planar source, normal UV, no Pilot labels, transforms, dimensions or model assets.
const skin=new PlaneGeometry(.12,.08,24,16),p=skin.getAttribute('position'),n=p.count;
skin.setAttribute('skinIndex',new Uint16BufferAttribute(new Uint16Array(4*n),4));
skin.setAttribute('skinWeight',new Float32BufferAttribute(Array.from({length:4*n},(_,k)=>k%4===0?1:0),4));
const layers=[{inset:.12,depth:.0015},{inset:.3,depth:.003},{inset:.44,depth:.0045}];
const test=(rx:number)=>anatomicalOpening(skin,{name:'ExampleSocket',layers,
 level:(g,i)=>Math.hypot((p.getX(i)-.006)/rx,(p.getY(i)-.003)/.012)-1,
 toward:(p,q,z)=>[.006+(p[0]-.006)*(1-q),.003+(p[1]-.003)*(1-q),p[2]-z]});
const shape=test(.017),other=test(.020),map=shape.userData.anatomicalOpenings[0],pos=shape.getAttribute('position');
assert.deepEqual(Array.from(pos.array.slice(0,n*3)),Array.from(p.array));assert.equal(shape.getAttribute('uv').count,pos.count);
assert.equal(map.rings.length,4);assert(map.removedTriangles>10);assert(map.rings[0].length>=10);
for (let j=0;j<4;j++) for(const i of map.rings[j]) {assert(Math.abs(pos.getZ(i)+(layers[j-1]?.depth??0))<1e-7);assert.equal(shape.getAttribute('skinWeight').getX(i),1);}
const counts=new Map<string,number>();const index=shape.index!;
for(let i=0;i<index.count;i+=3)for(let j=0;j<3;j++){const x=index.getX(i+j),y=index.getX(i+(j+1)%3),k=[Math.min(x,y),Math.max(x,y)].join(':');counts.set(k,(counts.get(k)??0)+1);}
for(const ring of map.rings)for(let j=0;j<ring.length;j++){const a=ring[j],b=ring[(j+1)%ring.length];assert.equal(counts.get([Math.min(a,b),Math.max(a,b)].join(':')),2);}
assert.deepEqual(test(.017).userData.anatomicalOpenings,[map]);assert.equal(skin.userData.anatomicalOpenings,undefined);assert.notEqual(other.userData.anatomicalOpenings[0].removedTriangles,map.removedTriangles);
const cube:Patch={vertices:[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],faces:[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],labels:{editable:4}};
const CC=subdividePatch(cube,2);assert.equal(CC.faces.length,96);assert.equal(CC.labels.editable,4);assert(CC.faces.every(q=>q.length===4));
console.log('Synthetic mixed-size orbital openings: indexed skin preserved; all wall edges welded; adjustable physical depth; two subdivision levels keep coarse semantic IDs.');

import {ribbonDepthShell} from '../../base/model/ribbon-depth-shell';
for(const depth of [new Vector3(0,0,3),new Vector3(1,-2,4)]){
 const axis=depth.clone().normalize(),shell=ribbonDepthShell(depth),point=new Vector3(.7,-.2,.3);
 for(const scale of [.001,1,100]){const [outer,inner]=shell(point,.12*scale,.08*scale);
  assert(Math.abs(outer.clone().sub(inner).dot(axis)-.08*scale)<1e-12);
  assert(outer.clone().sub(inner).cross(axis).length()<1e-12);
  assert(Math.abs(outer.clone().sub(point).dot(axis)-.12*scale)<1e-12);}
 assert.throws(()=>shell(point,0,-1));
}
assert.throws(()=>ribbonDepthShell(new Vector3()));
console.log('Rigid-axis ribbon shell preserves footprint and physical thickness with a rotated frame at three scales.');
