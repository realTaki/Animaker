import {Box3,Vector3,Vector4,Matrix4,Sphere} from 'three';

/**
 * Opt-in conservative mesh-local animated bounds for standard Three SkinnedMesh
 * with four stored slots (at most four active influences). Caller updates
 * scene/bones/bind matrices first and owns cache invalidation after edits.
 * Never changes vertices, weights, geometry, rig, material or frustumCulled.
 * A valid call updates only mesh.boundingSphere. Invalid inputs throw; they
 * are not interpreted as a trustworthy exact fallback.
 */
const finite=x=>x.every(Number.isFinite);
const affine=m=>!!m&&m.elements?.length===16&&finite(m.elements)&&Math.abs(m.elements[3])<=1e-12&&Math.abs(m.elements[7])<=1e-12&&Math.abs(m.elements[11])<=1e-12&&Math.abs(m.elements[15]-1)<=1e-12;
const same=(a,b)=>!!a&&!!b&&a.length===b.length&&a.every((x,i)=>x===b[i]);
const version=a=>a?.version??a?.data?.version??null;
const fail=s=>{throw new TypeError('AnimatedSkinBounds: '+s)};
function attributes(mesh){
 if(!mesh?.isSkinnedMesh||typeof mesh.computeBoundingSphere!=='function'||!mesh.geometry?.getAttribute)fail('standard SkinnedMesh required');
 const attrs=['position','skinIndex','skinWeight'].map(k=>mesh.geometry.getAttribute(k));
 const [p,j,w]=attrs;
 if(!p||!j||!w||p.itemSize!==3||j.itemSize!==4||w.itemSize!==4||!Number.isInteger(p.count)||p.count<=0||p.count!==j.count||p.count!==w.count||j.normalized)fail('position and exactly four stored index/weight slots required');
 if(!affine(mesh.bindMatrix)||!affine(mesh.bindMatrixInverse))fail('finite affine bind matrices required');
 const {bones,boneInverses}=mesh.skeleton??{};
 if(!Array.isArray(bones)||!Array.isArray(boneInverses)||!bones.length||bones.length!==boneInverses.length)fail('aligned native skeleton required');
 return attrs;
}
function inspectSource(mesh,attrs,collectBoxes){
 const [p,j,w]=attrs,bones=mesh.skeleton.bones,bi=mesh.skeleton.boneInverses;
 const boxes=new Map(),allSlots=new Set();let smin=Infinity,smax=-Infinity;
 const vec=new Vector3(),pos=new Vector3(),js=new Vector4(),ws=new Vector4();
 for(let v=0;v<p.count;v++){
  pos.fromBufferAttribute(p,v);js.fromBufferAttribute(j,v);ws.fromBufferAttribute(w,v);
  const s=ws.x+ws.y+ws.z+ws.w;
  if(!finite(pos.toArray())||!finite(ws.toArray())||ws.x<0||ws.y<0||ws.z<0||ws.w<0||!Number.isFinite(s)||!(s>0))fail('finite positions and nonnegative positive-sum weights required');
  smin=Math.min(smin,s);smax=Math.max(smax,s);
  for(let k=0;k<4;k++){
   const b=js.getComponent(k);
   // Native stock skinning may read even zero-weight slots; all must be valid.
   if(!Number.isInteger(b)||b<0||b>=bones.length)fail('invalid skin joint slot');
   allSlots.add(b);
   if(ws.getComponent(k)===0||!collectBoxes)continue;
   if(!affine(bi[b]))fail('invalid inverse bind');
   if(!boxes.has(b))boxes.set(b,{id:b,box:new Box3(),bind:bi[b].elements.slice(),combined:new Matrix4().multiplyMatrices(bi[b],mesh.bindMatrix)});
   const z=boxes.get(b);vec.copy(pos).applyMatrix4(z.combined);
   if(!finite(vec.toArray()))fail('nonfinite joint-local position');
   z.box.expandByPoint(vec);
  }
 }
 const ids=[...allSlots];validatePose(mesh,ids);
 return {records:[...boxes.values()],ids,smin,smax};
}
function validatePose(mesh,ids){
 if(!affine(mesh.bindMatrix)||!affine(mesh.bindMatrixInverse))fail('invalid current bind transform');
 const {bones,boneInverses}=mesh.skeleton??{};
 if(!Array.isArray(bones)||!Array.isArray(boneInverses)||bones.length!==boneInverses.length)fail('invalid current skeleton');
 for(const id of ids)if(!affine(bones[id]?.matrixWorld)||!affine(boneInverses[id]))fail('invalid referenced bone/inverse bind');
}
function activeMorph(mesh){
 const v=mesh.morphTargetInfluences;
 if(v==null)return false;
 if((!Array.isArray(v)&&!ArrayBuffer.isView(v))||typeof v.every!=='function'||typeof v.some!=='function')fail('invalid morph influence vector');
 if(!finite(v))fail('nonfinite morph influence');
 return v.some(x=>x!==0);
}
function validateActiveMorphPositions(mesh,p){
 const morph=mesh.geometry.morphAttributes?.position,weights=mesh.morphTargetInfluences;
 // Three supports normals-only morphs: no positional offsets to inspect.
 if(!morph?.length)return;
 if(!weights||morph.length>weights.length)fail('invalid positional morph influence count');
 const q=new Vector3();
 for(let i=0;i<morph.length;i++){
  if(weights[i]===0)continue;
  const a=morph[i];if(!a||a.itemSize!==3||a.count!==p.count)fail('invalid active positional morph attribute');
  for(let k=0;k<a.count;k++){q.fromBufferAttribute(a,k);if(!finite(q.toArray()))fail('nonfinite active morph position')}
 }
}
function validSphere(s){return !!s&&Number.isFinite(s.radius)&&s.radius>=0&&finite(s.center.toArray())}
export class AnimatedSkinBounds {
 constructor(mesh,{padding=1e-6}={}){
  if(!Number.isFinite(padding)||padding<0)fail('finite nonnegative padding required');
  this.mesh=mesh;this.padding=padding;this.reason=null;
  const attrs=attributes(mesh),src=inspectSource(mesh,attrs,true);
  if(!src.records.length)fail('no positive influenced bones');
  this.world=new Box3();this.part=new Box3();this.sphere=new Sphere();this.local=new Box3();this.valid=true;
  this.geometry=mesh.geometry;this.attrs=attrs;this.versions=attrs.map(version);this.skeleton=mesh.skeleton;
  this.bind=mesh.bindMatrix.elements.slice();this.records=src.records;this.smin=src.smin;this.smax=src.smax;this.ids=src.ids;
  // Bone identities and inverse matrices track cache provenance for all slots.
  this.bones=src.ids.map(id=>mesh.skeleton.bones[id]);this.inverse=src.ids.map(id=>mesh.skeleton.boneInverses[id].elements.slice());
 }
 invalidate(reason='explicit invalidation'){this.valid=false;this.reason=String(reason)}
 exact(reason){
  const m=this.mesh,attrs=attributes(m);
  inspectSource(m,attrs,false);
  if(activeMorph(m))validateActiveMorphPositions(m,attrs[0]);
  m.computeBoundingSphere();
  if(!validSphere(m.boundingSphere)){m.boundingSphere=null;fail('stock exact computation did not produce a finite sphere')}
  return {mode:'exact-fallback',reason};
 }
 update(){
  const m=this.mesh,attrs=attributes(m);
  if(!this.valid)return this.exact(this.reason);
  if(m.geometry!==this.geometry||m.skeleton!==this.skeleton||attrs.some((a,i)=>a!==this.attrs[i]||version(a)!==this.versions[i])||!same(m.bindMatrix.elements,this.bind))return this.exact('changed source geometry/bind; rebuild cache');
  validatePose(m,this.ids);
  if(this.ids.some((id,i)=>m.skeleton.bones[id]!==this.bones[i]||!same(m.skeleton.boneInverses[id].elements,this.inverse[i])))return this.exact('changed bone identity/inverse bind');
  if(activeMorph(m))return this.exact('active native morph');
  const bones=m.skeleton.bones;
  this.world.makeEmpty();
  for(const p of this.records){this.part.copy(p.box).applyMatrix4(bones[p.id].matrixWorld);this.world.union(this.part)}
  // Same frozen conservative rule, with actual positive weight-sum extrema.
  const lo=this.world.min,hi=this.world.max;
  for(let k=0;k<3;k++){
   const a=lo.getComponent(k),b=hi.getComponent(k),vals=[a*this.smin,a*this.smax,b*this.smin,b*this.smax];
   lo.setComponent(k,Math.min(...vals));hi.setComponent(k,Math.max(...vals));
  }
  this.local.copy(this.world).applyMatrix4(m.bindMatrixInverse).expandByScalar(this.padding);
  this.local.getBoundingSphere(this.sphere);
  if(!validSphere(this.sphere))return this.exact('conservative sphere numerically invalid');
  if(!m.boundingSphere)m.boundingSphere=new Sphere();
  m.boundingSphere.copy(this.sphere);return {mode:'conservative-joint-box',reason:null};
 }
}
