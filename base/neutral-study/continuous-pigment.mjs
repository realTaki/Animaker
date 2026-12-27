// Fixed surface-attached pigment on an existing indexed mesh. True parent
// triangles are clipped with smoothly interpolated parent colors/normals;
// no picture, alpha, camera, or mutation of parent geometry.
import * as T from 'three';
const sat=x=>Math.max(0,Math.min(1,x)),s=x=>{x=sat(x);return x*x*(3-2*x)};
const mix=(a,b,t)=>a.map((x,k)=>x+(b[k]-x)*t);
const avg=p=>p[0].map((_,k)=>p.reduce((v,x)=>v+x[k]/p.length,0));
function clip(poly,k){
 const out=[];for(let i=0;i<poly.length;i++){const a=poly[i],b=poly[(i+1)%poly.length],u=a[k],v=b[k];if(u>=0)out.push(a);if((u>=0)!==(v>=0)){const den=u-v,t=u/den;if(!Number.isFinite(den)||!Number.isFinite(t)||t<0||t>1)throw Error('Brush clipping overflow');out.push(mix(a,b,t));}}return out;
}
const floatAttribute=(a,size,count)=>a&&a.array instanceof Float32Array&&!a.normalized&&!a.isInterleavedBufferAttribute&&a.itemSize===size&&a.count===count&&a.array.length===size*count&&a.array.every(Number.isFinite);
const uintIndex=x=>x instanceof Uint8Array||x instanceof Uint16Array||x instanceof Uint32Array;
/** Fixed indexed opaque RGB pigment on a real parent. The non-interleaved,
 * non-normalized Float32 parent attributes must be POSITION/NORMAL vec3,
 * UV vec2, linear RGB vec3 (no alpha); a Uint unsigned index is required.
 * Every selected triangle must be non-degenerate and unique by unordered
 * parent index triple. `faceFilter` must return a boolean and at least one
 * parent face must be selected. A valid brush clipping nothing is null;
 * a malformed triangle, field or empty selection throws instead.
 * Offset and weldTolerance are in the same local units as parent positions
 * (metres for standard glTF; an explicitly scaled authoring surface may
 * have other units). minimumTriangleArea is in squared local units. The
 * default quantization 1e-7 is applied only within the same actual source
 * vertex/edge or one actual triangle's interior; distinct topological
 * seams/components with coincident coordinates are not blindly welded.
 * Same-provenance welds also require compatible actual source position/
 * normal, so a folded normal offset cannot merge distinct source points.
 * Fields/filters must be deterministic/pure; topology is assumed sound
 * outside this selected set. This is not a global intersection repair.
 * Output is Float32, opaque color only; caller chooses material/scene. */
export function clippedContinuousPigment(parent,{fields,faceFilter=()=>true,paint,offset=.0015,taper=[.009,.009,.24],strength=.85,weldTolerance=1e-7,minimumTriangleArea=1e-12}={}){
 const A=parent?.attributes?.position,N=parent?.attributes?.normal,U=parent?.attributes?.uv,C=parent?.attributes?.color,I=parent?.index?.array,count=A?.count;
 if(!Number.isInteger(count)||count<3||!floatAttribute(A,3,count)||!floatAttribute(N,3,count)||!floatAttribute(U,2,count)||!floatAttribute(C,3,count)||!uintIndex(I)||parent.index.itemSize!==1||parent.index.normalized||!I.length||I.length%3||Array.from(I).some(i=>i>=count)||C.array.some(x=>x<0||x>1)||typeof fields!=='function'||typeof faceFilter!=='function'||!Array.isArray(paint)||paint.length!==3||paint.some(x=>!Number.isFinite(x)||x<0||x>1)||!(offset>0&&offset<.01)||!Array.isArray(taper)||taper.length!==3||taper.some(x=>!Number.isFinite(x)||!(x>0))||!(strength>0&&strength<=1)||!Number.isFinite(weldTolerance)||!(weldTolerance>0&&weldTolerance<offset/10)||!Number.isFinite(minimumTriangleArea)||!(minimumTriangleArea>0))throw Error('Finite noninterleaved Float32 position/normal/UV/RGB, unsigned index and bounded brush parameters required');
 const scale=1/weldTolerance;if(!Number.isFinite(scale)||A.array.some(x=>!Number.isSafeInteger(Math.round(x*scale))))throw Error('Parent coordinates exceed reliable weld quantization range');
 const V=[],F=[],colors=[],normals=[],sourceCoordinates=[],map=new Map(),parentFaces=new Set();let selected=0;
 function provenance(a,ids,face){
  const support=ids.filter((_,j)=>a[13+j]>1e-9).sort((x,y)=>x-y);
  if(!support.length)throw Error('Invalid parent clipping barycentric support');
  return support.length===1?'v:'+support[0]:support.length===2?'e:'+support.join(','):'f:'+face;
 }
 function vertex(a,ids,face){
  const n=new T.Vector3(a[4],a[5],a[6]);if(!Number.isFinite(n.lengthSq())||n.lengthSq()<1e-12)throw Error('Invalid continuous surface normal');n.normalize();
  const p=[Math.fround(a[0]+offset*n.x),Math.fround(a[1]+offset*n.y),Math.fround(a[2]+offset*n.z)];
  const col=[a[7],a[8],a[9]].map((x,i)=>Math.fround(x+(paint[i]-x)*strength*s(Math.min(a[10]/taper[0],a[11]/taper[1],a[12]/taper[2]))));
  if(p.some(x=>!Number.isFinite(x)||!Number.isSafeInteger(Math.round(x*scale)))||col.some(x=>!Number.isFinite(x)||x<0||x>1))throw Error('Invalid Float32 pigment output');
  const key=provenance(a,ids,face)+'|'+p.map(x=>Math.round(x*scale)).join(',');
  if(map.has(key)){
   const i=map.get(key);if(a.slice(0,3).some((x,k)=>Math.abs(x-sourceCoordinates[3*i+k])>1.5*weldTolerance)||n.toArray().some((x,k)=>Math.abs(x-normals[3*i+k])>2e-5))throw Error('Inconsistent continuous pigment weld source or normal');if(col.some((x,k)=>Math.abs(x-colors[3*i+k])>2e-5))throw Error('Inconsistent continuous pigment weld color');return i;
  }
  const i=V.length/3;map.set(key,i);V.push(...p);sourceCoordinates.push(...a.slice(0,3));normals.push(...n.toArray());colors.push(...col);return i;
 }
 for(let k=0;k<I.length;k+=3){
  const ids=Array.from(I.slice(k,k+3)),filter=faceFilter(ids.map(i=>U.getX(i)));if(typeof filter!=='boolean')throw Error('Face filter must return boolean');if(!filter)continue;selected++;
  const key=ids.slice().sort((x,y)=>x-y).join(',');if(new Set(ids).size!==3||parentFaces.has(key))throw Error('Degenerate or duplicate selected parent triangle');parentFaces.add(key);
  const p0=new T.Vector3().fromBufferAttribute(A,ids[0]),p1=new T.Vector3().fromBufferAttribute(A,ids[1]).sub(p0),p2=new T.Vector3().fromBufferAttribute(A,ids[2]).sub(p0),edgeScale=p1.length()*p2.length(),cross=p1.clone().cross(p2).length();if(!Number.isFinite(edgeScale)||!Number.isFinite(cross)||!(edgeScale>0)||cross<=edgeScale*1e-12)throw Error('Collinear or degenerate selected parent triangle');
  const values=ids.map((i,j)=>{const x=A.getX(i),y=A.getY(i),z=A.getZ(i),u=U.getX(i),f=fields(x,y,z,u);if(!Array.isArray(f)||f.length!==3||f.some(v=>!Number.isFinite(v)))throw Error('Brush fields must return three finite numbers');const q=[x,y,z,u,N.getX(i),N.getY(i),N.getZ(i),C.getX(i),C.getY(i),C.getZ(i),...f,...[0,1,2].map(k=>k===j?1:0)];if(q.some(v=>!Number.isFinite(v)))throw Error('Invalid parent attributes');return q});
  let p=clip(clip(clip(values,10),11),12);if(p.length<3)continue;
  const center=vertex(avg(p),ids,k/3),ids2=p.map(a=>vertex(a,ids,k/3));
  for(let j=0;j<ids2.length;j++){
   const a=center,b=ids2[j],c=ids2[(j+1)%ids2.length];if(a===b||b===c||c===a)continue;
   const x=new T.Vector3().fromArray(V,3*b).sub(new T.Vector3().fromArray(V,3*a)),y=new T.Vector3().fromArray(V,3*c).sub(new T.Vector3().fromArray(V,3*a)),cross2=x.cross(y).lengthSq();if(!Number.isFinite(cross2))throw Error('Nonfinite pigment area');if(cross2<=4*minimumTriangleArea*minimumTriangleArea)continue;
   F.push(a,b,c);
  }
 }
 if(!selected)throw Error('Face filter selected no actual parent triangles');
 if(!F.length)return null;
 // Clip slivers below the stated local area threshold without carrying
 // unreferenced vertices. Existing eligible patches retain ordered values.
 const used=new Set(F),remap=new Map(),P=[],Ng=[],Cg=[];for(let i=0;i<V.length/3;i++)if(used.has(i)){remap.set(i,P.length/3);P.push(...V.slice(3*i,3*i+3));Ng.push(...normals.slice(3*i,3*i+3));Cg.push(...colors.slice(3*i,3*i+3));}
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(P,3));g.setAttribute('normal',new T.Float32BufferAttribute(Ng,3));g.setAttribute('color',new T.Float32BufferAttribute(Cg,3));g.setIndex(F.map(i=>remap.get(i)));g.computeBoundingSphere();if(!g.attributes.position.array.every(Number.isFinite)||!g.attributes.normal.array.every(Number.isFinite)||!g.attributes.color.array.every(Number.isFinite)||!g.boundingSphere||!Number.isFinite(g.boundingSphere.radius)||![g.boundingSphere.center.x,g.boundingSphere.center.y,g.boundingSphere.center.z].every(Number.isFinite))throw Error('Nonfinite final pigment geometry');return g;
}
