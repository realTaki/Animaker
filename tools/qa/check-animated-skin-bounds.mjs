import assert from 'node:assert/strict';
import * as T from 'three';
import {AnimatedSkinBounds} from '../../base/preview/animated-skin-bounds.mjs';

// Analytic API guard fixture only; scientific validation is separate real native replay.
let checks=0;
const ok=(a,m)=>{assert(a,m);checks++};
const eq=(a,b,m)=>{assert.equal(a,b,m);checks++};
const bad=(fn)=>{assert.throws(fn,TypeError);checks++};
function fixture(){
 const g=new T.BufferGeometry();
 g.setAttribute('position',new T.Float32BufferAttribute([-.3,0,0,.5,.1,0,.1,.6,.2],3));
 g.setAttribute('skinIndex',new T.Uint16BufferAttribute([0,1,0,0,0,1,1,0,1,0,0,0],4));
 // Unequal positive sums are deliberately part of the API contract.
 g.setAttribute('skinWeight',new T.Float32BufferAttribute([.6,.2,0,0,.1,1.2,0,0,.7,.3,0,0],4));
 g.setIndex([0,1,2]);
 const mesh=new T.SkinnedMesh(g,new T.MeshBasicMaterial());
 const a=new T.Bone(),b=new T.Bone();a.add(b);mesh.add(a);b.position.set(.25,0,0);
 mesh.updateMatrixWorld(true);mesh.bind(new T.Skeleton([a,b]),new T.Matrix4());mesh.updateMatrixWorld(true);mesh.skeleton.update();
 return {mesh,a,b,g};
}
function contained(m){
 const a=m.geometry.getAttribute('position'),p=new T.Vector3();
 for(let i=0;i<a.count;i++){m.getVertexPosition(i,p);ok(p.distanceTo(m.boundingSphere.center)<=m.boundingSphere.radius+1e-6,'actual stock position must be enclosed')}
}
{
 const {mesh,a,b,g}=fixture(),P=g.attributes.position.array.slice(),J=g.attributes.skinIndex.array.slice(),W=g.attributes.skinWeight.array.slice(),cull=mesh.frustumCulled;
 const h=new AnimatedSkinBounds(mesh);eq(h.update().mode,'conservative-joint-box');contained(mesh);
 a.position.set(2,-.2,1);b.rotation.set(.3,.2,1.2);mesh.updateMatrixWorld(true);mesh.skeleton.update();
 eq(h.update().mode,'conservative-joint-box');contained(mesh);
 ok(P.every((v,i)=>v===g.attributes.position.array[i]));ok(J.every((v,i)=>v===g.attributes.skinIndex.array[i]));ok(W.every((v,i)=>v===g.attributes.skinWeight.array[i]));eq(mesh.frustumCulled,cull);
 g.attributes.position.setXYZ(0,-.5,0,.1);g.attributes.position.needsUpdate=true;
 eq(h.update().mode,'exact-fallback');contained(mesh);
 h.invalidate();eq(h.update().mode,'exact-fallback');contained(mesh);
}
{
 const {mesh,g}=fixture(),h=new AnimatedSkinBounds(mesh);
 g.morphAttributes.position=[new T.Float32BufferAttribute([0,2,0,0,1,0,0,0,1],3)];
 g.morphTargetsRelative=true;mesh.updateMorphTargets();mesh.morphTargetInfluences[0]=.5;
 eq(h.update().mode,'exact-fallback');contained(mesh);
 mesh.morphTargetInfluences[0]=NaN;bad(()=>h.update());
 mesh.morphTargetInfluences[0]=.5;g.morphAttributes.position[0].setX(0,NaN);bad(()=>h.update());
}
{
 const {mesh}=fixture();const h=new AnimatedSkinBounds(mesh);mesh.skeleton.boneInverses[1].makeTranslation(.03,0,0);
 eq(h.update().mode,'exact-fallback');contained(mesh);
 const g=fixture();const z=new AnimatedSkinBounds(g.mesh);g.mesh.skeleton.bones[0].matrixWorld.elements[0]=NaN;bad(()=>z.update());
}
bad(()=>new AnimatedSkinBounds({}));
bad(()=>new AnimatedSkinBounds(fixture().mesh,{padding:-1}));
bad(()=>new AnimatedSkinBounds(fixture().mesh,{padding:NaN}));
{
 const {mesh,g}=fixture();g.deleteAttribute('skinIndex');bad(()=>new AnimatedSkinBounds(mesh));
}
{
 const {mesh,g}=fixture();g.setAttribute('skinWeight',new T.Float32BufferAttribute([1,0,0,1,0,0,1,0,0],3));bad(()=>new AnimatedSkinBounds(mesh));
}
for(const v of [-1,NaN,Infinity]){
 const {mesh,g}=fixture();g.attributes.skinWeight.array[0]=v;bad(()=>new AnimatedSkinBounds(mesh));
}
{
 const {mesh,g}=fixture();g.attributes.skinWeight.array.fill(0,0,4);bad(()=>new AnimatedSkinBounds(mesh));
}
{
 const {mesh,g}=fixture();g.attributes.skinIndex.array[2]=65535;bad(()=>new AnimatedSkinBounds(mesh)); // invalid even at zero weight
}
{
 const {mesh,g}=fixture();g.attributes.position.array[0]=NaN;bad(()=>new AnimatedSkinBounds(mesh));
}
{
 const {mesh,g}=fixture();g.attributes.skinIndex.normalized=true;bad(()=>new AnimatedSkinBounds(mesh));
}
{
 const {mesh}=fixture();mesh.bindMatrix.elements[3]=.3;bad(()=>new AnimatedSkinBounds(mesh));
}
{
 const {mesh,g}=fixture();const h=new AnimatedSkinBounds(mesh);g.attributes.skinWeight.array[0]=NaN;g.attributes.skinWeight.needsUpdate=true;bad(()=>h.update());
}
{
 const {mesh}=fixture();const h=new AnimatedSkinBounds(mesh);h.invalidate();mesh.geometry.deleteAttribute('skinWeight');bad(()=>h.update());
}
{
 const {mesh}=fixture();const h=new AnimatedSkinBounds(mesh);h.invalidate();
 mesh.computeBoundingSphere=()=>{mesh.boundingSphere=new T.Sphere(new T.Vector3(NaN,0,0),1)};
 bad(()=>h.update());eq(mesh.boundingSphere,null);
}
{
 const {mesh}=fixture();const h=new AnimatedSkinBounds(mesh);
 mesh.morphTargetInfluences=new DataView(new ArrayBuffer(16));bad(()=>h.update());
}
console.log(JSON.stringify({analyticApiAssertions:checks,scope:'API contracts only; native source pose/pixel/enclosure replay separately.'}));
