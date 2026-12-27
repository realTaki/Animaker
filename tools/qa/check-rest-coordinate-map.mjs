import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import * as T from 'three';
import {mapUnboundRestGroup} from '../../base/neutral-study/rest-coordinate-map.mjs';
const root=new T.Group(),paint=new T.MeshBasicMaterial();
function cube(x,z){return new T.Mesh(new T.BoxGeometry(.10,.12,.10).rotateY(.20+x).translate(x,0,z),paint);}
const a=cube(0,0),b=cube(.045,.028),c=cube(.38,0),dup=new T.Mesh(a.geometry,paint);b.geometry.rotateX(.31).translate(0,.014,0);
root.add(a,b,c,dup);
const snapshot=g=>({pos:[...g.attributes.position.array],idx:[...g.index.array],uv:[...g.attributes.uv.array],norm:[...g.attributes.normal.array]});
const before=[a,b,c].map(m=>snapshot(m.geometry)),oldM=a.material,oldIdx=a.geometry.index,oldUV=a.geometry.attributes.uv;
assert.deepEqual(mapUnboundRestGroup(root,(x,y,z)=>[x,y,z]),{meshes:4,geometries:3,changedGeometries:0,changedVertices:0});
assert.deepEqual([a,b,c].map(m=>snapshot(m.geometry)),before);
const map=(x,y,z)=>[.78*x+.015*z,y+.07*x,z];const r=mapUnboundRestGroup(root,map);
assert.equal(r.meshes,4);assert.equal(r.geometries,3);assert.equal(r.changedGeometries,3);assert.equal(a.geometry,dup.geometry);assert.equal(a.material,oldM);assert.equal(a.geometry.index,oldIdx);assert.equal(a.geometry.attributes.uv,oldUV);
const after=[a,b,c].map(m=>snapshot(m.geometry));
for(let i=0;i<3;i++){
 assert.deepEqual(after[i].idx,before[i].idx);assert.deepEqual(after[i].uv,before[i].uv);
 for(let j=0;j<before[i].pos.length;j+=3){assert.deepEqual(after[i].pos.slice(j,j+3),map(...before[i].pos.slice(j,j+3)).map(Math.fround));assert(Math.abs(Math.hypot(...after[i].norm.slice(j,j+3))-1)<1e-5);}
}
assert.throws(()=>mapUnboundRestGroup(root,(x,y,z)=>x>.2?[NaN,y,z]:[x+.02,y,z]),/finite/);
assert.deepEqual([a,b,c].map(m=>snapshot(m.geometry)),after);
b.position.x=.1;assert.throws(()=>mapUnboundRestGroup(root,map),/Bake/);b.position.x=0;b.updateMatrix();
b.geometry.setAttribute('skinWeight',new T.Float32BufferAttribute(new Float32Array(b.geometry.attributes.position.count*4),4));assert.throws(()=>mapUnboundRestGroup(root,map),/binding/);b.geometry.deleteAttribute('skinWeight');
b.geometry.setAttribute('tangent',new T.Float32BufferAttribute(new Float32Array(b.geometry.attributes.position.count*4),4));assert.throws(()=>mapUnboundRestGroup(root,map),/tangents/);b.geometry.deleteAttribute('tangent');
b.geometry.morphAttributes.position=[b.geometry.attributes.position.clone()];assert.throws(()=>mapUnboundRestGroup(root,map),/morphs/);b.geometry.morphAttributes.position=[];
assert.throws(()=>mapUnboundRestGroup(new T.Group(),map),/at least one/);
// Storage and Float32-cast identity contract, not reported theoretical deltas.
const tri=new T.BufferGeometry();tri.setAttribute('position',new T.Float32BufferAttribute([1,1,1,2,1,1,1,2,1],3));tri.setIndex([0,1,2]);tri.computeVertexNormals();const single=new T.Mesh(tri,paint);
const oldTri=snapshot(tri.clone().setAttribute('uv',new T.Float32BufferAttribute([0,0,1,0,0,1],2)));
assert.equal(mapUnboundRestGroup(single,(x,y,z)=>[x+1e-12,y,z]).changedVertices,0);
assert.deepEqual([...tri.attributes.position.array],oldTri.pos);
for(const attr of [new T.Uint16BufferAttribute([0,1,0,1,0,0,0,0,1],3),new T.Float16BufferAttribute([0,1,0,1,0,0,0,0,1],3)]){
 const g=tri.clone();g.setAttribute('position',attr);assert.throws(()=>mapUnboundRestGroup(new T.Mesh(g,paint),map),/Float32/);
}
const wrongIndex=tri.clone();wrongIndex.setIndex(new T.Float32BufferAttribute([0,1,2],1));assert.throws(()=>mapUnboundRestGroup(new T.Mesh(wrongIndex,paint),map),/unsigned index/);
const emptyIndex=tri.clone();emptyIndex.setIndex(new T.Uint16BufferAttribute([],1));assert.throws(()=>mapUnboundRestGroup(new T.Mesh(emptyIndex,paint),map),/unsigned index/);
const sameP=tri.clone().setAttribute('position',tri.attributes.position);const pairGroup=new T.Group();pairGroup.add(single,new T.Mesh(sameP,paint));assert.throws(()=>mapUnboundRestGroup(pairGroup,map),/Aliased/);assert.deepEqual([...tri.attributes.position.array],oldTri.pos);
const storage=new Float32Array(18);storage.set([1,1,1,2,1,1,1,2,1]);const g1=new T.BufferGeometry(),g2=new T.BufferGeometry();g1.setAttribute('position',new T.BufferAttribute(storage.subarray(0,9),3));g2.setAttribute('position',new T.BufferAttribute(storage.subarray(6,15),3));const shared=new T.Group();shared.add(new T.Mesh(g1,paint),new T.Mesh(g2,paint));assert.throws(()=>mapUnboundRestGroup(shared,map),/Aliased/);
const wrongNormal=tri.clone().setAttribute('normal',new T.Float32BufferAttribute([1,0,0],3));assert.throws(()=>mapUnboundRestGroup(new T.Mesh(wrongNormal,paint),map),/position\/normal/);

const badDrawable=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial());root.add(badDrawable);assert.throws(()=>mapUnboundRestGroup(root,map),/triangle meshes/);root.remove(badDrawable);
const py=spawnSync('python',['-B','-c',`import json,sys,numpy as np
sys.path.insert(0,'base/qa')
from strict_crossing_gate import cross_exact
a=json.load(sys.stdin)
def cross(A,B):return cross_exact(np.array(A['pos']).reshape(-1,3),np.array(A['idx']).reshape(-1,3),np.array(B['pos']).reshape(-1,3),np.array(B['idx']).reshape(-1,3))
before,after=a
p,q=cross(before[0],before[1]),cross(after[0],after[1])
assert len(p)>0 and {tuple(x)for x in p}=={tuple(x)for x in q},(p.tolist(),q.tolist())
assert not len(cross(before[0],before[2])) and not len(cross(after[0],after[2]))
print('Actual affine-mapped triangle pairs identical:',len(p),'intersecting; separated pair 0')
`],{input:JSON.stringify([before,after]),encoding:'utf8'});process.stdout.write(py.stdout);process.stderr.write(py.stderr);assert.equal(py.status,0);
console.log('Rest group mapping fixture:',r,'indices/UV/material/shared geometry preserved, invalid inputs transactional.');
