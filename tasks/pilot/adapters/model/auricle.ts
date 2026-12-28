/** Independent ear surface and the short rooted hair below a long hairstyle.
 * Inputs use the author's Y-up, +Z-forward coordinates; dimensions in metres. */
import {BufferGeometry,Float32BufferAttribute,Vector3} from 'three';
import type {Stamp} from '../../../../base/model/sculpt';
import {triangleFront} from './triangle-surface';
import {surfaceStroke} from '../../../../base/model/surface-stroke';
import {grid} from '../../../../base/model/form';
export type EarForm={center:number[],width:number,height:number,depth:number,lean:number,flare:number,tilt:number,lobeTaper:number,lobeRake:number,tragus:number,helix:number,innerCup:number};
export function earField(e:EarForm,ax:number,y:number,z:number){
 const up=y-e.center[1],dz=z-e.center[2],h=e.height-e.depth,t=Math.max(-1,Math.min(1,up/e.height)),lobe=Math.max(0,-t),w=e.width*(1+.11*t-e.lobeTaper*lobe*lobe)-e.depth;
 const notch=e.tragus*Math.exp(-((t+.06)**2)/.052),shift=e.lobeRake*lobe*lobe-(dz>0?notch:0.);
 const a=(dz+e.lean*up-shift)/w,b=up/h,l=Math.hypot(a,b),rim=l<.01?-w:l*(l-1)/Math.hypot(a/w,b/h);
 const ridge=e.helix*Math.exp(-((l-.80)**2)/.038)*(1-.50*lobe);
 const bowl=e.innerCup*Math.exp(-((a+.1)**2+(b-.04)**2)/.22);
 return Math.hypot(Math.max(0,rim),(ax-e.center[0]+e.flare*dz-e.tilt*up-ridge+bowl)/1.14)-e.depth;
}
/** A continuous closed short-hair surface behind the ear. Actual pinna protrudes
 * from it; front/back curtain strands remain genuine occluders. Never a decal. */
export function temporalUndercoat(e:EarForm,side:number,style:{inset:number,span:number[],lean:number,centerShift?:number[],lobeRecess?:number,templeJoin?:{advance:number;rise:number;fade:number;frontRim?:{startDepth:number;endDepth:number;lowerHeight:number;upperHeight:number;inset:number}}}){
 const [x,y,z]=e.center, [thickness,hs,ws]=style.span;
 return grid(42,34,(u,v)=>{
  const lat=(v-.5)*Math.PI,az=(side>0?u:-u)*2*Math.PI;
  const dy=Math.sin(lat)*hs,dz=Math.cos(az)*Math.cos(lat)*ws-style.lean*dy;
  // The roots descend behind the ear, not as a circular disk between
  // pinna and cheek. The lower edge actually recedes into the scalp.
  const lower=Math.max(0,Math.min(1,(-dy/hs-.12)/.63)),recede=(style.lobeRecess??0)*lower*lower*(3-2*lower);
  const joint=style.templeJoin;
  const front=joint?Math.max(0,Math.min(1,dz/ws)):0;
  const lift=joint?Math.max(0,Math.min(1,(dy+joint.fade)/joint.fade)):0;
  const link=front*front*lift*lift*(3-2*lift);
  // The hairline joins the fringe above the auricle. At the tragus an
  // ellipsoid produces a separate round dark island. Give the anterior root
  // an authored oblique lower edge, keeping the posterior roots unchanged.
  const rim=joint?.frontRim,ramp=(a:number,b:number,x:number)=>{const t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t);};
  const seat=rim?rim.inset*ramp(rim.startDepth,rim.endDepth,dz/ws)*(1-ramp(rim.lowerHeight,rim.upperHeight,dy/hs)):0;

  return new Vector3(side*(x-style.inset-recede-seat-e.flare*.38*dz+e.tilt*dy+Math.sin(az)*Math.cos(lat)*thickness),y+dy+(style.centerShift?.[0]??0)+link*(joint?.rise??0),z+dz+(style.centerShift?.[1]??0)+link*(joint?.advance??0));
 },true);
}

import {meshPatch,subdividePatch,type PatchPoint} from './subdivision-patch';
export type AuricleCage={outline:(string|number)[][];rings:(string|number)[][];centre:number[];levels:number;postSculpt?:number;ridges?:{path:number[][];radius:number;liftMm:number}[];cup?:{center:number[];radii:number[];recessMm:number}};
/** Relief painted and sculpted on the very same rest-space ear chart. Returns
 * physical ridge/cup displacement in mm and two pigment weights. */
export function pinnaRelief(u:number,v:number,c:AuricleCage){
 let ridge=0,edge=0;
 for(const r of c.ridges??[]){let ds=Infinity;
  for(let j=1;j<r.path.length;j++){const a=r.path[j-1],b=r.path[j],dx=b[0]-a[0],dy=b[1]-a[1],t=Math.max(0,Math.min(1,((u-a[0])*dx+(v-a[1])*dy)/(dx*dx+dy*dy||1)));ds=Math.min(ds,Math.hypot(u-a[0]-t*dx,v-a[1]-t*dy));}
  const g=Math.exp(-.75*(ds/r.radius)**2);ridge=Math.max(ridge,r.liftMm*g);edge=Math.max(edge,g);}
 const cup=c.cup,depth=cup?Math.exp(-1.4*(((u-cup.center[0])/cup.radii[0])**2+((v-cup.center[1])/cup.radii[1])**2)):0;
 return {mm:ridge-depth*(cup?.recessMm??0),cup:depth,ridge:edge};
}
/** A closed, locally refinable auricle. The centre is the concha, then ridges,
 * lobule, and posterior root are actual connected surfaces. Named coarse
 * landmarks survive subdivision; the packing of this character is external. */
export function auriclePatch(e:EarForm,c:AuricleCage,side:1|-1){
 const vs:PatchPoint[]=[],faces:number[][]=[],labels:Record<string,number>={},N=c.outline.length;
 const put=(u:number,v:number,lift:number)=>{const up=e.height*v,dz=e.width*u-e.lean*up;return [side*(e.center[0]-e.flare*dz+e.tilt*up+lift*.001),e.center[1]+up,e.center[2]+dz] as PatchPoint;};
 vs.push(put(c.centre[0],c.centre[1],1.2+(1-(c.postSculpt??0))*pinnaRelief(c.centre[0],c.centre[1],c).mm));labels.concha=0;
 for(let i=0;i<c.rings.length;i++){const [region,scale,depth]=c.rings[i],q=Number(scale);for(let j=0;j<N;j++){
  const [id,u0,v0,lift0]=c.outline[j],u=c.centre[0]+q*(Number(u0)-c.centre[0]),v=c.centre[1]+q*(Number(v0)-c.centre[1]),isFront=i<=4;
  const lift=Number(depth)+Number(lift0)*q*(isFront?1:.48)+(isFront?(1-(c.postSculpt??0))*pinnaRelief(u,v,c).mm:0);const vid=vs.length;labels[region+':'+id]=vid;vs.push(put(u,v,lift));
  const next=1+i*N+(j+1)%N;if(i===0)faces.push([0,vid,next]);else faces.push([vid-N,vid,next,next-N]);
 }}
 const lastStart=1+(c.rings.length-1)*N,back=vs.length;vs.push(put(c.centre[0],c.centre[1],-3.6));labels.rear=back;
 for(let j=0;j<N;j++)faces.push([lastStart+j,back,lastStart+(j+1)%N]);
 if(side<0)for(const f of faces)f.reverse();
 const sub=subdividePatch({vertices:vs,faces,labels},c.levels);
 // Keep the coarse ring basis editable. Fine bifurcating cartilage belongs
 // across the evaluated conchal wall, not averaged into an oval by CC.
 if(c.postSculpt){const rest=meshPatch(sub);
  for(let i=0;i<sub.vertices.length;i++){const p=sub.vertices[i],v=(p[1]-e.center[1])/e.height,u=(p[2]-e.center[2]+e.lean*(p[1]-e.center[1]))/e.width;
   const t=Math.max(0,Math.min(1,(side*rest.normal[i*3]+e.flare*rest.normal[i*3+2]-.16)/.58)),f=t*t*(3-2*t);
   p[0]+=side*f*c.postSculpt*.001*pinnaRelief(u,v,c).mm;}}
 return meshPatch(sub);
}

/** Narrow tapered folds bound to the *subdivided* pinna. A line disappears
 * from the rear by physical surface occlusion; it is not a camera-facing
 * tattoo or an entire flat image of an ear. Controls: z/y chart and mm width. */
export function auricleCreases(surface:Stamp,e:EarForm,side:1|-1,paths:(string|number[])[][]):Stamp{
 const g=new BufferGeometry();g.setAttribute('position',new Float32BufferAttribute(surface.position,3));g.setIndex(surface.index);
 const sample=triangleFront(g,()=>true,.003,[2,1,0],side),vertices:PatchPoint[]=[],faces:number[][]=[];
 for(const [name,...arr] of paths){
  const c=arr.map(a=>{const [u,v,w]=a as number[],dy=v*e.height;return [e.center[2]+u*e.width-e.lean*dy,e.center[1]+dy,w*.001];});
  const m=surfaceStroke(String(name),c,(z,y)=>{const d=sample(z,y);if(d===null)throw Error('Ear crease left its actual pinna: '+name);return d;},0,0.00018,32);
  const p=m.geometry.getAttribute('position'),ix=m.geometry.index!,off=vertices.length;
  for(let i=0;i<p.count;i++)vertices.push([side*p.getZ(i),p.getY(i),p.getX(i)]);
  for(let i=0;i<ix.count;i+=3){const ids=[0,1,2].map(k=>off+ix.getX(i+k));const [a,b,c]=ids.map(k=>vertices[k]);
   const nx=(b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]);if(nx*side<0)ids.reverse();faces.push(ids);}
  m.geometry.dispose();m.material.dispose();
 }
 g.dispose();return meshPatch({vertices,faces});
}
