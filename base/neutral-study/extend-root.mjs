import * as T from 'three';
/**
 * Extend the indexed, closed root of actual transported ribbon geometry.
 * Supports the direct shared sweptRibbonData result (flat [u,v] UV buffer,
 * dimensions inferred from section count) and explicit-dimension adapters
 * with paired UV records. Return the same UV layout, preserve every
 * original body/terminal UV and POSITION exactly, remove ONLY old root
 * triangles. New upper rings copy original root UVs: no global UV remap.
 *
 * Supported input fields: vertices, faces, indices, uv, around/stations
 * (optional for direct shared result), sections for dimension inference.
 * Doesn't silently propagate stale morph/skin/texture metadata. Callers
 * with any additional vertex attributes must extend them explicitly.
 */
export function extendClosedRoot(data,centers,scales,{uvLayout=null}={}){
 // No silent loss of mesh-specific vertex attributes. This primitive
 // accepts the shared geometry data format, not a skinned/morphed or
 // prepainted BufferGeometry adapter. Additional attributes must be
 // extended explicitly by a caller with known semantics.
 for(const key of ['attributes','vertexAttributes','colors','vertexColors','normals','skinIndex','skinWeight','skinWeights','morphs','morphAttributes'])
  if(data[key]!==undefined)throw Error('Unsupported vertex attribute: '+key);
 const V=data.vertices;
 const S=data.stations??(data.sections?.length-1),A=data.around??((V.length-2)/(S+1)),N=(S+1)*A;
 if(!Number.isInteger(A)||A<3||!Number.isInteger(S)||S<1||V.length!==N+2||!Array.isArray(data.faces)||!data.indices||data.indices.length%3||data.indices.length===0)
  throw Error('Expected exact swept ribbon rings and root/tip capsule indices');
 if(!V.every(p=>p.length===3&&p.every(Number.isFinite)))throw Error('Invalid ribbon positions');
 const flat = uvLayout===null ? typeof data.uv?.[0]==='number' : uvLayout==='flat';
 if(uvLayout!==null&&!['flat','paired'].includes(uvLayout))throw Error('Invalid UV layout');
 const pair=flat?Array.from({length:data.uv?.length/2},(_,i)=>[data.uv[2*i],data.uv[2*i+1]]):data.uv?.map(x=>x.slice());
 if(!pair||pair.length!==V.length||!pair.every(q=>q.length===2&&q.every(Number.isFinite)))throw Error('Invalid matching ribbon UVs');
 if(centers.length!==scales.length||centers.length===0||!centers.every(c=>c.length===3&&c.every(Number.isFinite))||!scales.every(s=>Number.isFinite(s)&&s>0&&s<=1))
  throw Error('Invalid root extension');
 const vector=x=>new T.Vector3(...x),mean=j=>V.slice(j*A,(j+1)*A).reduce((a,p)=>a.add(vector(p)),new T.Vector3()).multiplyScalar(1/A);
 const root=mean(0),T0=mean(1).sub(root).normalize(),C=centers.map(vector),vertices=[],F=[],I=[],L=centers.length,shift=L*A;
 const body=V.slice(0,N),radial=body.slice(0,A).map(p=>vector(p).sub(root));
 if(T0.lengthSq()<.99)throw Error('Degenerate existing root direction');
 // A true continuation must approach the existing root along its
 // initial tangent, not fold past it or contain coincident stations.
 const path=[...C,root];
 for(let j=0;j<L;j++){
  const edge=path[j+1].clone().sub(path[j]);if(edge.lengthSq()<1e-12||edge.normalize().dot(T0)<=0.05)throw Error('Root path must continue toward the existing ribbon without reversing');
  const prev=C[j===0?0:j-1],next=j===L-1?root:C[j+1],t=next.clone().sub(prev).normalize();
  if(t.lengthSq()<.99)throw Error('Degenerate extension tangent');
  const q=new T.Quaternion().setFromUnitVectors(T0,t);for(const v of radial)vertices.push(v.clone().applyQuaternion(q).multiplyScalar(scales[j]).add(C[j]).toArray());
 }
 vertices.push(...body.map(p=>p.slice()),C[0].toArray(),V[N+1].slice());
 const directed=(a,b)=>data.faces.some(f=>f.length===4&&f.some((p,i)=>p===a&&f[(i+1)%f.length]===b));
 const standard=directed(0,1),reverse=directed(1,0);if(standard===reverse)throw Error('Expected exactly one directed root lateral edge');
 for(let j=0;j<L;j++)for(let k=0;k<A;k++){
  const a=j*A+k,b=j*A+(k+1)%A,c=a+A,d=b+A,f=[a,b,d,c];
  if(standard){F.push(f);I.push(a,b,c,b,d,c)}else{F.push(f.reverse());I.push(a,c,b,b,c,d)}
 }
 const remap=i=>i===N+1?N+shift+1:i+shift;
 let rootFaces=0,rootTriangles=0;
 for(const f of data.faces){if(f.includes(N)){rootFaces++;continue}F.push(f.map(remap))}
 for(let k=0;k<data.indices.length;k+=3){const f=Array.from(data.indices.slice(k,k+3));if(f.includes(N)){rootTriangles++;continue}I.push(...f.map(remap))}
 if(rootFaces!==A||rootTriangles!==A)throw Error('Expected a single root cap with around triangles');
 for(let k=0;k<A;k++){const a=k,b=(k+1)%A,f=standard?[N+shift,b,a]:[N+shift,a,b];F.push(f);I.push(...f)}
 // Copy angular UV coordinates of existing starting ring for the new
 // attachment. Keeping new V clamped at original root is preferable
 // to a silent remap of the old texture. A role may author a different
 // UV island for the added rings explicitly afterward.
 const uvPairs=[];for(let j=0;j<L;j++)uvPairs.push(...pair.slice(0,A).map(p=>p.slice()));
 uvPairs.push(...pair.slice(0,N).map(p=>p.slice()),pair[N].slice(),pair[N+1].slice());
 const stations=S+L;
 const sectionCenters=Array.from({length:stations+1},(_,j)=>vertices.slice(j*A,(j+1)*A).reduce((v,p)=>v.add(vector(p)),new T.Vector3()).multiplyScalar(1/A).toArray());
 // Do not spread old section frames or any unsupported stale metadata.
 return {vertices,faces:F,indices:I,uv:flat?uvPairs.flat():uvPairs,around:A,stations,rootExtendedRings:L,sectionCenters,uvLayout:flat?'flat':'paired'};
}
