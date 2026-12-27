import * as T from 'three';
/**
 * Apply the same fixed rest-space position map to a complete, caller-owned
 * set of unbound meshes in a common coordinate frame. Child transforms must
 * already be baked into geometry; vertex positions are the sole geometric
 * inputs. The root's own parent transform is irrelevant. The map itself is
 * responsible for injectivity/shape constraints. A continuous injective
 * deformation is not proof of triangle-discrete or posed collision freedom.
 *
 * Validate every mapping/geometry before mutation; callback must be pure,
 * deterministic, and use finite Float32-representable coordinates. Indexed topology, UV,
 * color, other nongeometric attributes, mesh identities and materials are
 * retained. Recompute actual normals and bounds on changed geometry only.
 * Duplicate geometry references in this root are transformed once. Callers
 * own these buffers and must not share them unknowingly outside this root.
 * Skin, morph or tangents cannot silently stay stale: operate before binding.
 * Recomputed normals replace authored normals on changed geometries;
 * other semantic geometry attributes require explicit caller handling.
 */
export function mapUnboundRestGroup(root,map){
 if(!(root instanceof T.Object3D)||typeof map!=='function')throw Error('Expected caller-owned unbound group and finite position map');
 const I=new T.Matrix4(),prepared=new Map(),spans=[];let meshes=0;
 root.traverse(o=>{
  if(o!==root){const local=o.matrixAutoUpdate?new T.Matrix4().compose(o.position,o.quaternion,o.scale):o.matrix;if(!local.equals(I))throw Error('Bake child transforms into common rest-coordinate frame');}
  if(o instanceof T.Line||o instanceof T.Points||o instanceof T.Sprite)throw Error('Map only ordinary unbound triangle meshes');
  if(!(o instanceof T.Mesh))return;meshes++;
  if(o instanceof T.SkinnedMesh||o instanceof T.InstancedMesh||o instanceof T.BatchedMesh)throw Error('Map only ordinary unbound meshes');
  const g=o.geometry;
  if(!(g instanceof T.BufferGeometry))throw Error('Expected triangle BufferGeometry');
  if(prepared.has(g))return;
  if(g.getAttribute('skinIndex')||g.getAttribute('skinWeight')||g.getAttribute('tangent')||Object.values(g.morphAttributes).some(a=>a.length))throw Error('Map before binding/morphs/tangents or explicitly rebuild them');
  const p=g.getAttribute('position'),n=g.getAttribute('normal'),idx=g.index,indices=idx?.array;
  const float3=a=>a?.isBufferAttribute&&!a.normalized&&a.itemSize===3&&a.array instanceof Float32Array&&Number.isInteger(a.count)&&a.array.length===3*a.count;
  const uintIndex=indices instanceof Uint8Array||indices instanceof Uint16Array||indices instanceof Uint32Array;
  if(!float3(p)||!p.count||(n&&(!float3(n)||n.count!==p.count))||(!idx&&p.count%3!==0)||(idx&&(!idx.isBufferAttribute||idx.normalized||idx.itemSize!==1||!uintIndex||!indices.length||indices.length%3!==0||Array.prototype.some.call(indices,i=>i>=p.count))))throw Error('Expected ordinary Float32 triangle position/normal and unsigned index buffers');
  // Reject aliasing any position/normal write span with another attribute,
  // including between distinct geometries. Same geometry instances map once.
  const fields=[...Object.entries(g.attributes),...(idx?[['index',idx]]:[])];
  for(const [name,a] of fields){
   const array=a.array??a.data?.array;if(!ArrayBuffer.isView(array))continue;
   const span={buffer:array.buffer,begin:array.byteOffset,end:array.byteOffset+array.byteLength,mutable:name==='position'||name==='normal'};
   if(spans.some(b=>(b.mutable||span.mutable)&&b.buffer===span.buffer&&b.begin<span.end&&span.begin<b.end))throw Error('Aliased position/normal attribute storage; map owned unique buffers');
   spans.push(span);
  }
  const out=new Float32Array(p.count*3);let changed=0;
  for(let i=0;i<p.count;i++){
   const x=p.getX(i),y=p.getY(i),z=p.getZ(i);
   if(![x,y,z].every(Number.isFinite))throw Error('Invalid rest vertex');
   const q=map(x,y,z);
   if(!Array.isArray(q)||q.length!==3||!q.every(v=>Number.isFinite(v)&&Number.isFinite(Math.fround(v))))throw Error('Map must return finite representable XYZ');
   const cast=q.map(Math.fround);out.set(cast,i*3);if(!Object.is(cast[0],x)||!Object.is(cast[1],y)||!Object.is(cast[2],z))changed++;
  }
  prepared.set(g,{p,out,changed});
 });
 if(!meshes)throw Error('Expected at least one mesh in common rest frame');
 let changedVertices=0,changedGeometries=0;
 for(const [g,{p,out,changed}] of prepared){
  if(!changed)continue;changedVertices+=changed;changedGeometries++;
  for(let i=0;i<p.count;i++)p.setXYZ(i,out[i*3],out[i*3+1],out[i*3+2]);
  p.needsUpdate=true;g.computeVertexNormals();g.normalizeNormals();g.computeBoundingBox();g.computeBoundingSphere();
 }
 return {meshes,geometries:prepared.size,changedGeometries,changedVertices};
}
