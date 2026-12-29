import {Box3,Vector3,Vector4,Matrix4,Sphere} from 'three';
/**
 * Conservative per-bone rest support for actual four-weight Three SkinnedMesh.
 * Only for immutable base positions, skin indices/weights and bind matrices.
 * Active morph, changed geometry/inverse binds or unsupported data => exact per-frame sphere.
 * Explicitly invalidates if cached source attributes change version, or caller calls invalidate().
 * Updates mesh.boundingSphere in mesh-local coordinates, not geometry or skeleton.
 */
const finite=x=>x.every(Number.isFinite);
const affine=m=>!!m&&finite(m.elements)&&Math.abs(m.elements[3])<=1e-12&&Math.abs(m.elements[7])<=1e-12&&Math.abs(m.elements[11])<=1e-12&&Math.abs(m.elements[15]-1)<=1e-12;
const same=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
const version=a=>a?.version??a?.data?.version??null;
export class AnimatedSkinBounds {
 constructor(mesh,{padding=1e-6}={}){
  this.mesh=mesh;this.padding=padding;this.reason=null;this.records=[];this.world=new Box3();this.part=new Box3();this.sphere=new Sphere();this.local=new Box3();this.valid=true;
  const g=mesh.geometry,attrs=['position','skinIndex','skinWeight'].map(k=>g.getAttribute(k));
  this.geometry=g;this.attrs=attrs;this.versions=attrs.map(version);this.skeleton=mesh.skeleton;this.bind=mesh.bindMatrix.elements.slice();
  const [p,j,w]=attrs;if(!mesh.isSkinnedMesh||!p||!j||!w||p.itemSize!==3||j.itemSize!==4||w.itemSize!==4||p.count!==j.count||p.count!==w.count||!affine(mesh.bindMatrix)||!Number.isFinite(padding)||padding<0){this.valid=false;this.reason='unsupported source attributes or bind';return}
  const bones=mesh.skeleton.bones,bi=mesh.skeleton.boneInverses,boxes=new Map();
  this.smin=Infinity;this.smax=-Infinity;
  const vec=new Vector3(),pos=new Vector3(),js=new Vector4(),ws=new Vector4();
  for(let v=0;v<p.count;v++){
   pos.fromBufferAttribute(p,v);js.fromBufferAttribute(j,v);ws.fromBufferAttribute(w,v);
   const s=ws.x+ws.y+ws.z+ws.w;
   if(!finite(pos.toArray())||!finite(ws.toArray())||ws.x<0||ws.y<0||ws.z<0||ws.w<0||!(s>0)){
    this.valid=false;this.reason='nonfinite/nonpositive skin weight or position';return
   }
   this.smin=Math.min(this.smin,s);this.smax=Math.max(this.smax,s);
   for(let k=0;k<4;k++){
    if(ws.getComponent(k)===0)continue;
    const b=js.getComponent(k);
    if(!Number.isInteger(b)||b<0||b>=bones.length||!affine(bi[b])){this.valid=false;this.reason='invalid influenced joint/inverse bind';return}
    if(!boxes.has(b))boxes.set(b,{id:b,box:new Box3(),bind:bi[b].elements.slice(),combined:new Matrix4().multiplyMatrices(bi[b],mesh.bindMatrix)})
    const z=boxes.get(b);vec.copy(pos).applyMatrix4(z.combined);z.box.expandByPoint(vec);
   }
  }
  this.records=[...boxes.values()];if(!this.records.length){this.valid=false;this.reason='no positive influenced bones'}
 }
 invalidate(reason='explicit invalidation'){this.valid=false;this.reason=reason}
 exact(reason){this.mesh.computeBoundingSphere();return {mode:'exact-fallback',reason}}
 update(){
  const m=this.mesh,attrs=['position','skinIndex','skinWeight'].map(k=>m.geometry.getAttribute(k));
  if(!this.valid)return this.exact(this.reason);
  if(m.geometry!==this.geometry||m.skeleton!==this.skeleton||attrs.some((a,i)=>a!==this.attrs[i]||version(a)!==this.versions[i])||!same(m.bindMatrix.elements,this.bind))return this.exact('changed source geometry/bind; rebuild cache');
  if(m.morphTargetInfluences?.some(v=>v!==0))return this.exact('active native morph');
  if(!affine(m.bindMatrixInverse))return this.exact('non-affine or invalid current mesh transform');
  const bones=m.skeleton.bones,bi=m.skeleton.boneInverses;
  this.world.makeEmpty();
  for(const p of this.records){
   if(!affine(bones[p.id].matrixWorld)||!same(bi[p.id].elements,p.bind))return this.exact('invalid current bone / changed inverse bind');
   this.part.copy(p.box).applyMatrix4(bones[p.id].matrixWorld);this.world.union(this.part)
  }
  // Each true world position is sum(weights)*a point in the union world AABB.
  // Weight sums are not presumed exactly 1 (actual Float32 sums deviate).
  const lo=this.world.min,hi=this.world.max;
  for(let k=0;k<3;k++){
   const a=lo.getComponent(k),b=hi.getComponent(k);
   const vals=[a*this.smin,a*this.smax,b*this.smin,b*this.smax];
   lo.setComponent(k,Math.min(...vals));hi.setComponent(k,Math.max(...vals));
  }
  this.local.copy(this.world).applyMatrix4(m.bindMatrixInverse).expandByScalar(this.padding);
  this.local.getBoundingSphere(this.sphere);
  if(!finite([...this.sphere.center.toArray(),this.sphere.radius])||this.sphere.radius<0)return this.exact('invalid computed sphere');
  if(!m.boundingSphere)m.boundingSphere=new Sphere();
  m.boundingSphere.copy(this.sphere);return {mode:'conservative-joint-box',reason:null}
 }
}
