import {BufferAttribute,BufferGeometry,Vector3,Triangle} from 'three';
/** Compose barycentric attributes on the closest actual source triangle, not
 * from a front-view XY plane. Supports different coordinate conventions; both
 * meshes must be in the same rest frame before building the correspondence. */
export function surfaceTransfer(g:BufferGeometry,accept:(id:number,g:BufferGeometry)=>boolean=()=>true){
 const a=g.getAttribute('position'),ix=g.index;
 const vv=Array.from({length:a.count},(_,i)=>new Vector3().fromBufferAttribute(a,i));
 const tris:{ids:number[];t:Triangle;mid:Vector3}[]=[];
 for(let i=0;i<(ix?.count??a.count);i+=3){const ids=[0,1,2].map(k=>ix?ix.getX(i+k):i+k);if(!ids.every(j=>accept(j,g)))continue;
 const t=new Triangle(vv[ids[0]],vv[ids[1]],vv[ids[2]]);if(t.getArea()>1e-15)tris.push({ids,t,mid:t.getMidpoint(new Vector3())});}
 if(!tris.length)throw Error('Missing transfer triangles');
 type Node={min:Vector3;max:Vector3;l?:Node;r?:Node;items?:number[]};
 const tree=(ids:number[]):Node=>{const min=new Vector3(Infinity,Infinity,Infinity),max=new Vector3(-Infinity,-Infinity,-Infinity);
 for(const i of ids)for(const p of [tris[i].t.a,tris[i].t.b,tris[i].t.c]){min.min(p);max.max(p);}
 if(ids.length<15)return {min,max,items:ids};
 const span=max.clone().sub(min),n=span.x>=span.y&&span.x>=span.z?0:span.y>=span.z?1:2;
 ids.sort((a,b)=>tris[a].mid.getComponent(n)-tris[b].mid.getComponent(n));const k=ids.length>>1;return {min,max,l:tree(ids.slice(0,k)),r:tree(ids.slice(k))};};
 const root=tree(tris.map((_,i)=>i)),pt=new Vector3(),clamped=new Vector3(),closest=new Vector3(),bary=new Vector3(),answer=new Vector3();
 return (xyz:readonly number[])=>{pt.set(xyz[0],xyz[1],xyz[2]);let best=Infinity,pick=-1;
 const lower=(nd:Node)=>clamped.copy(pt).clamp(nd.min,nd.max).distanceToSquared(pt);
 const visit=(nd:Node):void=>{if(lower(nd)>best)return;if(nd.items){for(const i of nd.items){tris[i].t.closestPointToPoint(pt,closest);const d=closest.distanceToSquared(pt);if(d<best){best=d;pick=i;answer.copy(closest);}}}
 else{const l=nd.l!,r=nd.r!;if(lower(l)<lower(r)){visit(l);visit(r);}else{visit(r);visit(l);}}};visit(root);
 const t=tris[pick];t.t.getBarycoord(answer,bary);const weights=bary.toArray(),ids=t.ids;
 return {ids,weights,distance:Math.sqrt(best),sample:(name:string)=>{const attr=g.getAttribute(name);if(!attr)throw Error('Missing transfer attribute: '+name);
 return Array.from({length:attr.itemSize},(_,k)=>ids.reduce((v,id,n)=>v+weights[n]*attr.getComponent(id,k),0));}};};
}
/** Compact a material/accessory submesh; no disconnected unused skin
 * positions, morphs, or private extras survive in the exported accessory. */
export function extractTriangles(g:BufferGeometry,idx:number[]){
 const geom=new BufferGeometry(),ids=Array.from(new Set(idx)),map=new Map(ids.map((v,i)=>[v,i]));
 for(const [name,a] of Object.entries(g.attributes)){const C=a.array.constructor as any,values=new C(ids.length*a.itemSize);
 ids.forEach((id,i)=>{for(let k=0;k<a.itemSize;k++)values[i*a.itemSize+k]=a.array[id*a.itemSize+k];});
 geom.setAttribute(name,new BufferAttribute(values,a.itemSize,a.normalized));}geom.setIndex(idx.map(i=>map.get(i)!));geom.computeBoundingSphere();return geom;
}

/** Reduce a layer's excess clearance to an immutable rest surface in 3D.
 * Distances and derivativeStep use the caller's units. A unitless weight in
 * [0,1] limits the affected region, e.g. an accessory edge or a scalp cap.
 * Intended for points already outside their support; this is not a global
 * collision solver. Validate mutual intersections and winding after export.
 * point() updates its argument; frame() moves the point and transports its
 * authored positive/negative face normal without averaging adjoining leaves. */
export function compressSurfaceClearance(
 support:BufferGeometry, options:{maximum:number; remaining:number; gain:number;
 derivativeStep:number; weight:(p:Readonly<Vector3>)=>number},
 accept?:(id:number,g:BufferGeometry)=>boolean
){
 const {maximum,remaining,gain,derivativeStep:h,weight}=options;
 if(![maximum,remaining,gain,h].every(Number.isFinite)||maximum<=0||remaining<0||gain<0||gain>1||h<=0)
  throw Error('Expected finite clearance distances, positive maximum/step and gain in [0,1]');
 const nearest=surfaceTransfer(support,accept);
 const influence=(p:Vector3)=>{if(![p.x,p.y,p.z].every(Number.isFinite))throw Error('Nonfinite position');
  const w=weight(p);if(!Number.isFinite(w)||w<0||w>1)throw Error('Expected clearance weight in [0,1]');return w;};
 const point=(p:Vector3)=>{const w=influence(p);if(w===0||gain===0)return p;
  const hit=nearest([p.x,p.y,p.z]),d=hit.distance,free=d-remaining;if(free<=0)return p;
  const a=maximum*(-Math.expm1(-gain*free/maximum))*w/d,q=hit.sample('position');
  return p.set(p.x+(q[0]-p.x)*a,p.y+(q[1]-p.y)*a,p.z+(q[2]-p.z)*a);};
 const frame=(p:Vector3,n:Vector3)=>{if(influence(p)===0||gain===0)return;
  const unit=n.clone().normalize();
  if(unit.lengthSq()===0){point(p);return;}
  const axis=new Vector3(0,Math.abs(unit.y)<.85?1:0,Math.abs(unit.y)<.85?0:1);
  const u=axis.cross(unit).normalize(),v=new Vector3().crossVectors(unit,u);
  const derivative=(t:Vector3)=>point(p.clone().addScaledVector(t,h)).sub(point(p.clone().addScaledVector(t,-h)));
  const normal=derivative(u).cross(derivative(v));
  if(normal.lengthSq()>Number.EPSILON*16*h**4)n.copy(normal).normalize();
  point(p);};
 return {point,frame};
}
