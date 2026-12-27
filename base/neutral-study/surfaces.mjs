// Object-space geometry primitives. No cameras, billboards, or pose-dependent morphs.
import * as T from 'three';
import {legacyStrandFrames} from './swept-ribbon.mjs';
export const sat=x=>Math.max(0,Math.min(1,x));
export const mix=(a,b,t)=>a+(b-a)*t;
export function table(rows,y){
  let i=1;while(i<rows.length-1 && rows[i][0]<y)i++;
  const a=rows[i-1],b=rows[i],t=sat((y-a[0])/(b[0]-a[0]));
  return a.slice(1).map((v,k)=>mix(v,b[k+1],t));
}
export function surface(name,nx,ny,fn,mat){
 const pos=[],uv=[],idx=[];
 for(let j=0;j<=ny;j++)for(let i=0;i<=nx;i++){
   const u=i/nx,v=j/ny;pos.push(...fn(u,v));uv.push(u,1-v);
   if(j&&i){let d=j*(nx+1)+i,c=d-1,b=d-(nx+1),a=b-1;idx.push(a,b,c,b,d,c)}
 }
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pos,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(idx);g.computeVertexNormals();g.computeBoundingSphere();
 const mesh=new T.Mesh(g,mat);mesh.name=name;return mesh;
}
export function ellipsoid(name,center,radii,mat){
 const obj=new T.Mesh(new T.SphereGeometry(1,36,24),mat);
 obj.name=name;obj.position.set(...center);obj.scale.set(...radii);return obj;
}
export function tube(name,points,rad,mat,samples=28){
 const curve=new T.CatmullRomCurve3(points.map(p=>new T.Vector3(...p)));
 const obj=new T.Mesh(new T.TubeGeometry(curve,samples,rad,7,false),mat);obj.name=name;return obj;
}
/** Original elliptical strand API, with a transported section frame and
 * a genuinely single vertex at an explicitly zero-width END. Positive
 * end widths keep the old open, UV-split strip topology. Interior zero
 * widths are pinches, not valid connected strips; reject instead of hiding
 * them under a thickness floor. */
export function strand(name,{path,width,thickness},mat){
 const validRow=r=>Array.isArray(r)&&r.length===2&&Array.from(r).every(Number.isFinite);
 if(!Array.isArray(width)||width.length<2||!Array.from(width).every(validRow)||width[0][0]!==0||width.at(-1)[0]!==1||
    width.some(([t,w],i)=>w<0||i>0&&t<=width[i-1][0]||i>0&&i<width.length-1&&w===0)||!width.some(r=>r[1]>0)||
    !Number.isFinite(thickness)||thickness<0)throw Error('Invalid strand width profile or thickness');
 const samples=32,around=16,{sections,length}=legacyStrandFrames(path,samples),pos=[],uv=[],idx=[],rows=[],seams=[];
 const push=(p,u,v)=>{const q=p.toArray().map(Math.fround);if(!q.every(Number.isFinite))throw Error('Nonfinite Float32 strand vertex');const i=pos.length/3;pos.push(...q);uv.push(u,1-v);return i;};
 for(const s of sections){
  const [w]=table(width,s.t),v=s.t;
  if(w===0){if(v!==0&&v!==1)throw Error('Interior zero-width strand');rows.push([push(s.center,.5,v)]);continue;}
  // Preserve the legacy positive-width thickness behavior; the zero-width
  // endpoint above has NO floor and is not a duplicate terminal ring.
  const h=Math.max(.0005,thickness*w),normal=s.tangent.clone().cross(s.side).normalize(),ring=[];
  for(let j=0;j<=around;j++){
   const a=2*Math.PI*(j%around)/around;
   ring.push(push(s.center.clone().addScaledVector(s.side,w*Math.cos(a)).addScaledVector(normal,h*Math.sin(a)),j/around,v));
  }
  if(new Set(ring.slice(0,around).map(i=>pos.slice(3*i,3*i+3).join(','))).size!==around)throw Error('Collapsed Float32 strand section');
  rows.push(ring);seams.push([ring[0],ring.at(-1)]);
 }
 for(let i=0;i<samples;i++){
  const a=rows[i],b=rows[i+1];if(a.length===1&&b.length===1)throw Error('No positive-width strand section');
  for(let j=0;j<around;j++){
   if(a.length===1)idx.push(a[0],b[j+1],b[j]);
   else if(b.length===1)idx.push(a[j],a[j+1],b[0]);
   else idx.push(a[j],a[j+1],b[j],a[j+1],b[j+1],b[j]);
  }
 }
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pos,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(idx);
 // Validate actual stored triangle areas. The UV seam duplicates a vertex
 // ONLY between adjacent faces, never within a triangle. Normal continuity
 // is explicitly restored across the split on each positive ring.
 const P=g.getAttribute('position'),point=i=>new T.Vector3().fromBufferAttribute(P,i);
 for(let i=0;i<idx.length;i+=3){const a=point(idx[i]),b=point(idx[i+1]),c=point(idx[i+2]),area=b.sub(a).cross(c.sub(a)).length()*.5;if(!Number.isFinite(area)||area<=Math.max(Number.MIN_VALUE,length*length*1e-12))throw Error('Degenerate actual strand triangle');}
 g.computeVertexNormals();const n=g.getAttribute('normal');for(const [a,b]of seams){const q=new T.Vector3().fromBufferAttribute(n,a).add(new T.Vector3().fromBufferAttribute(n,b));if(!Number.isFinite(q.lengthSq())||q.lengthSq()===0)throw Error('Undefined strand seam normal');q.normalize();n.setXYZ(a,q.x,q.y,q.z);n.setXYZ(b,q.x,q.y,q.z);}
 if(Array.from(n.array).some(x=>!Number.isFinite(x)))throw Error('Nonfinite strand normal');g.computeBoundingSphere();const mesh=new T.Mesh(g,mat);mesh.name=name;return mesh;
}
