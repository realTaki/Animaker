// Fixed surface-attached pigment on an existing indexed mesh. The
// polygon is clipped in its true parent triangles; normals and material
// colors are interpolated from the real parent vertices so neighboring
// polygons meet along the same displaced edge. No picture, alpha or camera.
import * as T from 'three';
const sat=x=>Math.max(0,Math.min(1,x)),s=x=>{x=sat(x);return x*x*(3-2*x)};
const mix=(a,b,t)=>a.map((x,k)=>x+(b[k]-x)*t);
const avg=p=>p[0].map((_,k)=>p.reduce((v,x)=>v+x[k]/p.length,0));
function clip(poly,k){
 const out=[];for(let i=0;i<poly.length;i++){const a=poly[i],b=poly[(i+1)%poly.length],u=a[k],v=b[k];if(u>=0)out.push(a);if((u>=0)!==(v>=0))out.push(mix(a,b,u/(u-v)));}return out;
}
/** Make actual indexed, opaque color geometry on a real indexed parent.
 * faceFilter and per-vertex three signed field values define the brush;
 * field values are linearly interpolated over actual triangles. Parent
 * UV maps and colors are unchanged. Offset is along continuous vertex
 * normal, not a per-triangle separated normal or camera-facing decal. */
export function clippedContinuousPigment(parent,{fields,faceFilter=()=>true,paint,offset=.0015,taper=[.009,.009,.24],strength=.85}){
 const A=parent?.attributes?.position,N=parent?.attributes?.normal,U=parent?.attributes?.uv,C=parent?.attributes?.color,I=parent?.index?.array;
 if(!A||!N||!U||!C||!I||!I.length||I.length%3||A.itemSize!==3||N.itemSize!==3||U.itemSize!==2||C.itemSize<3||!A.count||[N,U,C].some(a=>a.count!==A.count)||Array.from(I).some(i=>!Number.isInteger(i)||i<0||i>=A.count)||typeof fields!=='function'||typeof faceFilter!=='function'||!Array.isArray(paint)||paint.length!==3||paint.some(x=>!Number.isFinite(x)||x<0||x>1)||!(offset>0&&offset<.01)||!Array.isArray(taper)||taper.length!==3||taper.some(x=>!Number.isFinite(x)||!(x>0))||!(strength>0&&strength<=1))throw Error('Indexed physical surface/normal/UV/color, finite brush and bounded offset required');
 const V=[],F=[],colors=[],normals=[],map=new Map();
 function vertex(a){
  const n=new T.Vector3(a[4],a[5],a[6]);if(!Number.isFinite(n.lengthSq())||n.lengthSq()<1e-12)throw Error('Invalid continuous surface normal');n.normalize();
  const p=[Math.fround(a[0]+offset*n.x),Math.fround(a[1]+offset*n.y),Math.fround(a[2]+offset*n.z)];
  const col=[a[7],a[8],a[9]].map((x,i)=>Math.fround(x+(paint[i]-x)*strength*s(Math.min(a[10]/taper[0],a[11]/taper[1],a[12]/taper[2]))));
  const key=p.map(x=>Math.round(x*1e7)).join(',');
  if(map.has(key)){
   const i=map.get(key);if(col.some((x,k)=>Math.abs(x-colors[3*i+k])>2e-5))throw Error('Inconsistent continuous pigment weld color');return i;
  }
  const i=V.length/3;map.set(key,i);V.push(...p);normals.push(...n.toArray());colors.push(...col);return i;
 }
 for(let k=0;k<I.length;k+=3){
  const ids=Array.from(I.slice(k,k+3));if(!faceFilter(ids.map(i=>U.getX(i))))continue;
  const values=ids.map(i=>{const x=A.getX(i),y=A.getY(i),z=A.getZ(i),u=U.getX(i),f=fields(x,y,z,u);if(!Array.isArray(f)||f.length!==3||f.some(v=>!Number.isFinite(v)))throw Error('Brush fields must return three finite numbers');const q=[x,y,z,u,N.getX(i),N.getY(i),N.getZ(i),C.getX(i),C.getY(i),C.getZ(i),...f];if(q.some(v=>!Number.isFinite(v))||q.slice(7,10).some(v=>v<0||v>1))throw Error('Invalid parent attributes');return q});
  let p=clip(clip(clip(values,10),11),12);if(p.length<3)continue;
  const center=vertex(avg(p)),ids2=p.map(vertex);
  for(let j=0;j<ids2.length;j++){
   const a=center,b=ids2[j],c=ids2[(j+1)%ids2.length];if(a===b||b===c||c===a)continue;
   const x=new T.Vector3().fromArray(V,3*b).sub(new T.Vector3().fromArray(V,3*a)),y=new T.Vector3().fromArray(V,3*c).sub(new T.Vector3().fromArray(V,3*a));if(x.cross(y).lengthSq()<=4e-24)continue;
   F.push(a,b,c);
  }
 }
 if(!F.length)return null;
 // A microscopic clipped triangle may be rejected. Compact only orphan
 // vertices; normal validated parent patches retain exact ordering.
 const used=new Set(F),remap=new Map(),P=[],Ng=[],Cg=[];for(let i=0;i<V.length/3;i++)if(used.has(i)){remap.set(i,P.length/3);P.push(...V.slice(3*i,3*i+3));Ng.push(...normals.slice(3*i,3*i+3));Cg.push(...colors.slice(3*i,3*i+3));}
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(P,3));g.setAttribute('normal',new T.Float32BufferAttribute(Ng,3));g.setAttribute('color',new T.Float32BufferAttribute(Cg,3));g.setIndex(F.map(i=>remap.get(i)));g.computeBoundingSphere();return g;
}
